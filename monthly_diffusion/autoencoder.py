"""Shared factorized FiLM, raw fixed-transfer bypasses, and beta-VAE heads.

Read Encoder.forward and Decoder.forward in order. Each stage adds learned
FiLM-conditioned updates to an unnormalized fixed pooling/interpolation path.
Statics are pooled once during construction. Encoder and decoder share FiLM.
"""

import torch
from torch import nn
from torch.nn import functional as F
from .ecc import BucketedECC, PaddedECC
from .preprocessing import LatentNormalizer


class FiLM(nn.Module):
    """Condition one mesh on geography, cyclic calendar features and optional CO2."""

    def __init__(
        self,
        width,
        statics,
        *,
        include_co2=True,
        calendar="monthly",
        hidden_width=None,
        month_width=None,
        month_depth=2,
        co2_hidden_width=None,
        co2_depth=2,
    ):
        super().__init__()
        hidden_width = width if hidden_width is None else hidden_width
        if (
            not isinstance(hidden_width, int)
            or isinstance(hidden_width, bool)
            or hidden_width < 1
        ):
            raise ValueError("FiLM hidden_width must be a positive integer")
        month_width = hidden_width if month_width is None else month_width
        for name, value in (
            ("month_width", month_width),
            ("month_depth", month_depth),
            ("co2_depth", co2_depth),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if co2_hidden_width is not None and (
            not isinstance(co2_hidden_width, int)
            or isinstance(co2_hidden_width, bool)
            or co2_hidden_width < 1
        ):
            raise ValueError("co2_hidden_width must be a positive integer or None")
        self.hidden_width = hidden_width
        self.month_width = month_width
        self.month_depth = month_depth
        self.co2_hidden_width = co2_hidden_width
        self.co2_depth = co2_depth
        self.include_co2 = include_co2
        if calendar != "monthly":
            raise ValueError("Only monthly calendar conditioning is supported")
        calendar_channels = 2
        self.register_buffer(
            "static_fields", statics.detach().clone(), persistent=False
        )
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.static = nn.Sequential(
            nn.Linear(2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 2 * width)
        )
        month_layers = [nn.Linear(calendar_channels, month_width)]
        for _ in range(month_depth - 1):
            month_layers.extend([nn.SiLU(), nn.Linear(month_width, month_width)])
        self.month = nn.Sequential(*month_layers)
        self.month_affine = nn.Sequential(nn.SiLU(), nn.Linear(month_width, 2 * width))
        if co2_hidden_width is None:
            self.co2_shift = nn.Linear(1, width, bias=False)
        else:
            layers = [nn.Linear(1, co2_hidden_width), nn.SiLU()]
            for _ in range(co2_depth - 1):
                layers.extend(
                    [nn.Linear(co2_hidden_width, co2_hidden_width), nn.SiLU()]
                )
            layers.append(nn.Linear(co2_hidden_width, width))
            self.co2_shift = nn.Sequential(*layers)
        nn.init.zeros_(self.static[-1].weight)
        nn.init.zeros_(self.static[-1].bias)
        nn.init.zeros_(self.month_affine[-1].weight)
        nn.init.zeros_(self.month_affine[-1].bias)
        co2_output = self.co2_shift if co2_hidden_width is None else self.co2_shift[-1]
        nn.init.zeros_(co2_output.weight)
        if co2_output.bias is not None:
            nn.init.zeros_(co2_output.bias)

    def modulation(self, month, co2, *, batch_statics=False):
        """Compute learned conditioning once per level, within this forward pass.

        Geography is identical across the batch. Its learned projection can be
        broadcast, then reused by every refiner at this level. Keep its graph:
        caching it across optimizer steps would use stale weights/gradients.
        """
        statics = self.static_fields
        if batch_statics:
            statics = statics.expand(month.shape[0], -1, -1)
        static_scale, static_shift = self.static(statics).chunk(2, dim=-1)
        month_scale, month_shift = self.month_affine(self.month(month)).chunk(2, dim=-1)
        scale = 1 + static_scale + month_scale[:, None, :]
        co2_shift = self.co2_shift(co2)[:, None, :] if self.include_co2 else None
        return (scale, static_shift, month_shift[:, None, :], co2_shift)

    def forward(self, features, month, co2, *, modulation=None):
        if modulation is None:
            modulation = self.modulation(month, co2, batch_statics=True)
        scale, static_shift, month_shift, co2_shift = modulation
        features = self.norm(features)
        features = features * scale
        features = features + static_shift + month_shift
        features = F.silu(features)
        if co2_shift is not None:
            features = features + co2_shift
        return features


class MeanPool(nn.Module):
    """Average fixed geographic fields from one grid/mesh onto the next."""

    def __init__(self, mapping):
        super().__init__()
        self.n_target = mapping.n_target
        self.register_buffer("sender", mapping.edge_set.sender.clone())
        self.register_buffer("receiver", mapping.edge_set.receiver.clone())
        counts = torch.bincount(self.receiver, minlength=self.n_target)
        self.register_buffer("count", counts.float().clamp_min(1))

    def forward(self, values):
        result = values.new_zeros(values.shape[0], self.n_target, values.shape[-1])
        index = self.receiver[None, :, None].expand(
            values.shape[0], -1, values.shape[-1]
        )
        result.scatter_add_(1, index, values[:, self.sender])
        return result / self.count.to(values)[None, :, None]


class FixedTransfer(nn.Module):
    """Unnormalized bypass: local means down, barycentric interpolation up.

    The map supplies fixed geometry, never learned weights. Ocean source masks
    weight the average; target masks only switch support on/off. In particular,
    a partly wet target keeps the amplitude of a constant wet source field.
    """

    def __init__(self, mapping):
        super().__init__()
        self.n_target = mapping.n_target
        sender, receiver = (mapping.edge_set.sender, mapping.edge_set.receiver)
        if mapping.metadata.get("kind") == "barycentric":
            column = mapping.metadata["weight_column"]
            weight = mapping.edge_set.edge_attr[:, column].clone()
        else:
            weight = torch.ones_like(sender, dtype=torch.float32)
        total = torch.zeros(self.n_target).scatter_add_(0, receiver, weight)
        weight = weight / total[receiver].masked_fill(total[receiver] == 0, 1)
        self.register_buffer("sender", sender.clone(), persistent=False)
        self.register_buffer("receiver", receiver.clone(), persistent=False)
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, values, *, source_mask=None, target_mask=None):
        weights = self.weight.to(values)[None, :, None]
        if source_mask is not None:
            weights = weights * source_mask[:, self.sender, None].to(values)
        messages = values[:, self.sender]
        messages = torch.where(weights > 0, messages, 0) * weights
        result = values.new_zeros(values.shape[0], self.n_target, values.shape[-1])
        index = self.receiver[None, :, None].expand_as(messages)
        result.scatter_add_(1, index, messages)
        if source_mask is not None:
            total = values.new_zeros(values.shape[0], self.n_target, 1)
            total.scatter_add_(1, index[:, :, :1], weights)
            result = result / total.masked_fill(total == 0, 1)
        if target_mask is not None:
            result = result.masked_fill((target_mask <= 0)[..., None], 0)
        return result


class RefinementBlock(nn.Module):
    """ECC update from conditioned features, added to the unnormalized skip."""

    def __init__(self, width, edge_channels, mlp_ratio=0, *, mask_policy="support"):
        super().__init__()
        if mlp_ratio != 0:
            raise ValueError("The release refiner is ECC-only")
        self.spatial = PaddedECC(
            width,
            width,
            edge_channels,
            width,
            residual=True,
            aggregation="mean",
            mask_policy=mask_policy,
        )

    def forward(self, features, conditioned_features, mapping, node_mask=None):
        return self.spatial(
            conditioned_features,
            features,
            mapping,
            source_mask=node_mask,
            target_mask=node_mask,
        )


class Encoder(nn.Module):
    """Physical grid -> fine mesh -> coarse mesh -> latent channels."""

    def __init__(
        self,
        channels,
        geometry,
        *,
        statics,
        width=32,
        film_hidden_width=None,
        film_month_width=64,
        film_month_depth=7,
        film_co2_width=64,
        film_co2_depth=2,
        latent_channels=4,
        refiners=(6, 6, 4),
    ):
        super().__init__()
        if len(refiners) != len(geometry.meshes):
            raise ValueError("Supply one refiner count for each mesh")
        if 0 < 0 or 0 < 0 < 1 / width:
            raise ValueError("MLP width must be positive, or ratio zero for an old AE")
        self.geometry = geometry
        self.width, self.latent_channels = (width, latent_channels)
        self.variational = bool(True)
        self.film_hidden_width = (
            width if film_hidden_width is None else film_hidden_width
        )
        self.film_month_width = (
            self.film_hidden_width if film_month_width is None else film_month_width
        )
        self.film_month_depth = film_month_depth
        self.film_co2_width = film_co2_width
        self.film_co2_depth = film_co2_depth
        self.spatial_latent_normalization = bool(False)
        self.latent_norm = nn.Identity()
        self.refiner_counts = tuple(refiners)
        self.refiner_mlp_ratio = 0
        self.full_path_film = bool(False)
        self.conditioned_pooling = bool(False)
        self.residual_film_only = True
        self.mask_policy = "support"
        self.legacy_boolean_masks = bool(False)
        self.transfer_bypass = bool(True)
        self.condition_transfers = bool(True)
        self.co2_film_levels = tuple(())
        self.condition_on_co2 = bool(True)
        self.calendar = "monthly"
        n_levels = len(geometry.meshes) + 1
        if any((i < 0 or i >= n_levels for i in ())):
            raise ValueError("CO2 FiLM level is outside the hierarchy")
        if (
            statics.ndim != 3
            or statics.shape[0] != 2
            or statics[0].numel() != geometry.grid.n_nodes
        ):
            raise ValueError(
                "statics must contain normalized topography and land mask: [2, latitude, longitude]"
            )
        self.film = nn.ModuleList()
        self.static_pools = nn.ModuleList([MeanPool(m) for m in geometry.down_maps])
        fields = statics.detach().cpu().permute(1, 2, 0).flatten(0, 1)[None]
        for level in range(n_levels):
            if level > 0:
                fields = self.static_pools[level - 1](fields)
            self.film.append(
                FiLM(
                    width,
                    fields,
                    hidden_width=self.film_hidden_width,
                    month_width=self.film_month_width,
                    month_depth=self.film_month_depth,
                    co2_hidden_width=self.film_co2_width,
                    co2_depth=self.film_co2_depth,
                    calendar="monthly",
                    include_co2=True and (not () or level in ()),
                )
            )
        self.position = nn.Sequential(
            nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.register_buffer("grid_xyz", geometry.grid.xyz)
        self.input_projection = nn.Linear(channels, width)
        self.latent_projection = nn.Linear(width, latent_channels)
        self.down = nn.ModuleList()
        self.down_bypass = nn.ModuleList()
        self.refiners = nn.ModuleList()
        for level, mapping in enumerate(geometry.down_maps):
            convolution = BucketedECC if level == 0 else PaddedECC
            self.down.append(
                convolution(
                    width,
                    width,
                    mapping.edge_set.edge_attr_dim,
                    width,
                    residual=False,
                    aggregation="mean",
                    mask_policy="support",
                )
            )
            self.down_bypass.append(FixedTransfer(mapping))
            nn.init.zeros_(self.down[-1].out_proj.weight)
            nn.init.zeros_(self.down[-1].out_proj.bias)
            edges = geometry.neighbor_maps[level].edge_set.edge_attr_dim
            self.refiners.append(
                nn.ModuleList(
                    [
                        RefinementBlock(width, edges, 0, mask_policy="support")
                        for _ in range(refiners[level])
                    ]
                )
            )
        self.log_variance_projection = nn.Linear(width, latent_channels)
        nn.init.zeros_(self.log_variance_projection.weight)
        nn.init.constant_(self.log_variance_projection.bias, -4.0)

    def forward(self, state, month, co2, *, node_mask=None, return_distribution=False):
        masks = [None] * len(self.film)
        if node_mask is not None:
            masks[0] = node_mask.flatten(1).to(state.dtype)
            for level, pool in enumerate(self.static_pools):
                masks[level + 1] = pool(masks[level][..., None])[..., 0]
                if level == 0:
                    masks[level + 1] = (masks[level + 1] > 0).to(masks[0].dtype)
        features = torch.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        features = features.permute(0, 2, 3, 1).flatten(1, 2)
        features = self.input_projection(features)
        features = features + self.position(self.grid_xyz.to(features))[None]
        terms = [film.modulation(month, co2) for film in self.film]
        for level, convolution in enumerate(self.down):
            bypass = self.down_bypass[level](
                features, source_mask=masks[level], target_mask=masks[level + 1]
            )
            conditioned = self.film[level](
                features, month, co2, modulation=terms[level]
            )
            features = convolution(
                conditioned,
                None,
                self.geometry.down_maps[level],
                source_mask=masks[level],
                target_mask=masks[level + 1],
            )
            features = bypass + features
            for block in self.refiners[level]:
                conditioned = self.film[level + 1](
                    features, month, co2, modulation=terms[level + 1]
                )
                features = block(
                    features,
                    conditioned,
                    self.geometry.neighbor_maps[level],
                    masks[level + 1],
                )
        mean = self.latent_norm(self.latent_projection(features))
        if return_distribution:
            return (mean, self.log_variance_projection(features).clamp(-20, 10))
        return mean


class Decoder(nn.Module):
    """Latent channels -> coarse mesh -> fine mesh -> physical grid."""

    def __init__(
        self,
        channels,
        geometry,
        grid_shape,
        *,
        statics=None,
        width=32,
        film_hidden_width=None,
        film_month_width=64,
        film_month_depth=7,
        film_co2_width=64,
        film_co2_depth=2,
        latent_channels=4,
        refiners=(6, 6, 4),
        film=None,
    ):
        super().__init__()
        if len(refiners) != len(geometry.meshes):
            raise ValueError("Supply one refiner count for each mesh")
        if 0 < 0 or 0 < 0 < 1 / width:
            raise ValueError("MLP width must be positive, or ratio zero for an old AE")
        self.geometry = geometry
        self.residual_film_only = True
        self.mask_policy = "support"
        self.legacy_boolean_masks = bool(False)
        self.transfer_bypass = bool(True)
        self.condition_transfers = bool(True)
        self.grid_shape, self.channels = (tuple(grid_shape), channels)
        self.co2_film_levels = tuple(())
        self.condition_on_co2 = bool(True)
        self.calendar = "monthly"
        n_levels = len(geometry.meshes) + 1
        if any((i < 0 or i >= n_levels for i in ())):
            raise ValueError("CO2 FiLM level is outside the hierarchy")
        self.film = film if film is not None else nn.ModuleList()
        self.static_pools = nn.ModuleList([MeanPool(m) for m in geometry.down_maps])
        if film is None:
            if statics is None or tuple(statics.shape) != (2, *self.grid_shape):
                raise ValueError(
                    "Supply statics with shape [2, latitude, longitude], or share encoder.film"
                )
            fields = statics.detach().cpu().permute(1, 2, 0).flatten(0, 1)[None]
            for level in range(n_levels):
                if level > 0:
                    fields = self.static_pools[level - 1](fields)
                self.film.append(
                    FiLM(
                        width,
                        fields,
                        hidden_width=film_hidden_width,
                        month_width=film_month_width,
                        month_depth=film_month_depth,
                        co2_hidden_width=film_co2_width,
                        co2_depth=film_co2_depth,
                        calendar="monthly",
                        include_co2=True and (not () or level in ()),
                    )
                )
        self.latent_expand = nn.Linear(latent_channels, width)
        self.output_projection = nn.Linear(width, channels)
        self.up = nn.ModuleList()
        self.up_bypass = nn.ModuleList()
        self.refiners = nn.ModuleList()
        for level in reversed(range(len(geometry.meshes))):
            mapping = geometry.up_maps[level]
            self.up.append(
                PaddedECC(
                    width,
                    width,
                    mapping.edge_set.edge_attr_dim,
                    width,
                    residual=False,
                    aggregation="mean",
                    mask_policy="support",
                )
            )
            self.up_bypass.append(FixedTransfer(mapping))
            nn.init.zeros_(self.up[-1].out_proj.weight)
            nn.init.zeros_(self.up[-1].out_proj.bias)
            edges = geometry.neighbor_maps[level].edge_set.edge_attr_dim
            self.refiners.append(
                nn.ModuleList(
                    [
                        RefinementBlock(width, edges, 0, mask_policy="support")
                        for _ in range(refiners[level])
                    ]
                )
            )

    def forward(self, latent, month, co2, *, node_mask=None):
        masks = [None] * len(self.film)
        if node_mask is not None:
            masks[0] = node_mask.flatten(1).to(latent.dtype)
            for level, pool in enumerate(self.static_pools):
                masks[level + 1] = pool(masks[level][..., None])[..., 0]
                if level == 0:
                    masks[level + 1] = (masks[level + 1] > 0).to(masks[0].dtype)
        features = self.latent_expand(latent)
        for step, convolution in enumerate(self.up):
            level = len(self.up) - step - 1
            film = self.film[level + 1]
            modulation = film.modulation(month, co2)
            for block in self.refiners[step]:
                conditioned = film(features, month, co2, modulation=modulation)
                features = block(
                    features,
                    conditioned,
                    self.geometry.neighbor_maps[level],
                    masks[level + 1],
                )
            bypass = self.up_bypass[step](
                features, source_mask=masks[level + 1], target_mask=masks[level]
            )
            conditioned = film(features, month, co2, modulation=modulation)
            features = convolution(
                conditioned,
                None,
                self.geometry.up_maps[level],
                source_mask=masks[level + 1],
                target_mask=masks[level],
            )
            features = bypass + features
        fields = self.output_projection(features)
        return fields.reshape(latent.shape[0], *self.grid_shape, self.channels).permute(
            0, 3, 1, 2
        )


class Autoencoder(nn.Module):
    """Shared FiLM beta-VAE; encode/forward use posterior means.

    Training explicitly calls sample_reconstruction. Its independent posterior
    draw is used for reconstruction, while diffusion always uses encoded means.
    Constructor flags are retained only for loading the release's records.
    """

    def __init__(
        self,
        channels,
        geometry,
        grid_shape,
        *,
        statics,
        preprocessor=None,
        latent_normalizer=None,
        width=32,
        film_hidden_width=None,
        film_month_width=64,
        film_month_depth=7,
        film_co2_width=64,
        film_co2_depth=2,
        latent_channels=4,
        refiners=(6, 6, 4),
        mask_aware=False,
        **release_options,
    ):
        super().__init__()
        _check_release_options(release_options)
        self.preprocessor = preprocessor
        if latent_normalizer is None:
            latent_normalizer = LatentNormalizer()
        self.latent_normalizer = latent_normalizer
        if preprocessor is not None:
            if (
                len(preprocessor.variables) != channels
                or len({v.component for v in preprocessor.variables}) != 1
            ):
                raise ValueError(
                    "AE preprocessing must describe exactly this component's channels"
                )
        self.encoder = Encoder(
            channels,
            geometry,
            statics=statics,
            width=width,
            film_hidden_width=film_hidden_width,
            film_month_width=film_month_width,
            film_month_depth=film_month_depth,
            film_co2_width=film_co2_width,
            film_co2_depth=film_co2_depth,
            latent_channels=latent_channels,
            refiners=refiners,
        )
        self.decoder = Decoder(
            channels,
            geometry,
            grid_shape,
            width=width,
            film_hidden_width=film_hidden_width,
            film_month_width=film_month_width,
            film_month_depth=film_month_depth,
            film_co2_width=film_co2_width,
            film_co2_depth=film_co2_depth,
            latent_channels=latent_channels,
            refiners=refiners,
            film=self.encoder.film,
        )
        self.mask_aware = bool(mask_aware)
        self.climate_latent = None

    def encode(self, state, month, co2, *, node_mask=None):
        """Encode deterministically; for a VAE, return the posterior mean."""
        if self.mask_aware and node_mask is None:
            node_mask = torch.isfinite(state[:, 0])
        return self.encoder(state, month, co2, node_mask=node_mask)

    def encode_distribution(self, state, month, co2, *, node_mask=None):
        """Return the VAE's mean and log variance, both [batch, node, channel]."""
        if self.mask_aware and node_mask is None:
            node_mask = torch.isfinite(state[:, 0])
        return self.encoder(
            state, month, co2, node_mask=node_mask, return_distribution=True
        )

    def sample_reconstruction(self, state, month, co2, *, node_mask=None):
        """Decode a reparameterized posterior draw; preserve ocean mask handling."""
        if self.mask_aware and node_mask is None:
            node_mask = torch.isfinite(state[:, 0])
        mean, log_variance = self.encode_distribution(
            state, month, co2, node_mask=node_mask
        )
        latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        fields = self.decode(latent, month, co2, node_mask=node_mask)
        return (fields, mean, log_variance)

    def decode(self, latent, month, co2, *, node_mask=None):
        return self.decoder(latent, month, co2, node_mask=node_mask)

    def forward(self, state, month, co2, *, node_mask=None):
        if self.mask_aware and node_mask is None:
            node_mask = torch.isfinite(state[:, 0])
        latent = self.encode(state, month, co2, node_mask=node_mask)
        fields = self.decode(latent, month, co2, node_mask=node_mask)
        return (fields, latent)

    def to_physical(self, fields, *, time=None):
        """Restore a normalized batch to the selected variables' physical units."""
        if self.preprocessor is None:
            raise RuntimeError(
                "Attach fitted preprocessing when constructing or loading the AE"
            )
        component = self.preprocessor.variables[0].component
        return self.preprocessor.decode_tensor(fields, component, time=time)

    @torch.no_grad()
    def reconstruct(self, fields, *, co2=None, batch_size=4):
        """Reconstruct an xarray Dataset in physical units, using this AE's statistics."""
        import numpy as np
        import xarray as xr
        from .rollout import co2_values, calendar_features
        from .preprocessing import validate_fields, validate_units

        if self.preprocessor is None:
            raise RuntimeError(
                "Attach fitted preprocessing before reconstructing physical fields"
            )
        variables = self.preprocessor.variables
        component = variables[0].component
        names = [variable.name for variable in variables]
        validate_fields(
            fields,
            names,
            cadence="6h" if self.encoder.calendar == "day_hour" else "monthly",
        )
        validate_units(fields, variables)
        grid_lat = (
            self.encoder.geometry.grid.lat.reshape(self.decoder.grid_shape)[:, 0]
            .cpu()
            .numpy()
        )
        grid_lon = (
            self.encoder.geometry.grid.lon.reshape(self.decoder.grid_shape)[0]
            .cpu()
            .numpy()
        )
        if not np.allclose(fields.lat, grid_lat, atol=1e-05) or not np.allclose(
            fields.lon, grid_lon, atol=1e-05
        ):
            raise ValueError("Dataset coordinates differ from the AE grid")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        device = next(self.parameters()).device
        months = calendar_features(fields.time, self.encoder.calendar).to(device)
        if self.encoder.condition_on_co2 or self.climate_latent is not None:
            forcing = torch.as_tensor(
                self.preprocessor.encode_co2(co2_values(co2, fields.time)).values,
                dtype=torch.float32,
                device=device,
            )[:, None]
        else:
            forcing = torch.zeros(len(fields.time), 1, device=device)
        batches = []
        for start in range(0, len(fields.time), batch_size):
            normalized = self.preprocessor.encode(
                fields.isel(time=slice(start, start + batch_size)), component
            ).compute()
            state = torch.as_tensor(
                np.stack(
                    [
                        normalized[name].transpose("time", "lat", "lon").values
                        for name in names
                    ],
                    axis=1,
                ),
                dtype=torch.float32,
                device=device,
            )
            prediction, _ = self(
                state,
                months[start : start + batch_size],
                forcing[start : start + batch_size],
            )
            batches.append(
                self.to_physical(
                    prediction,
                    time=fields.time.isel(time=slice(start, start + batch_size)),
                )
                .cpu()
                .numpy()
            )
        values = np.concatenate(batches)
        result = xr.Dataset(
            {
                name: (("time", "lat", "lon"), values[:, index])
                for index, name in enumerate(names)
            },
            coords={name: fields[name] for name in ("time", "lat", "lon")},
        )
        for variable in variables:
            result[variable.name].attrs = dict(
                self.preprocessor.stats[variable.name]["attrs"]
            )
            result[variable.name].attrs.setdefault("units", variable.units)
        return result

    def save(self, path):
        """Save weights, geometry, preprocessing and latent normalization together."""
        from .loading import save_model

        save_model(self, path)

    @classmethod
    def load(cls, path, *, device=None):
        from .loading import load_autoencoder

        return load_autoencoder(path, device=device)


def _check_release_options(options):
    """Accept selected checkpoint keyword names; reject retired architectures."""
    expected = {
        "co2_film_levels": (),
        "condition_on_co2": True,
        "calendar": "monthly",
        "refiner_mlp_ratio": 0,
        "residual_film_only": True,
        "mask_policy": "support",
        "legacy_boolean_masks": False,
        "transfer_bypass": True,
        "condition_transfers": True,
        "spatial_latent_normalization": False,
        "full_path_film": False,
        "conditioned_pooling": False,
        "variational": True,
        "latent_climate": False,
        "encoder_full_path_film": False,
        "encoder_conditioned_pooling": False,
    }
    for key, value in options.items():
        if key not in expected:
            raise TypeError(f"Unknown autoencoder parameter: {key}")
        if key == "co2_film_levels":
            value = tuple(value)
        if key == "condition_transfers" and value is None:
            value = True
        if value != expected[key]:
            raise ValueError(
                f"Unsupported release architecture option: {key}={value!r}"
            )
