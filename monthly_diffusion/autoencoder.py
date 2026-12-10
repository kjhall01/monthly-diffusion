"""Spherical autoencoders with FiLM, spatial mixing and channel mixing.

Read Encoder.forward(), then Decoder.forward(). Each walks its meshes directly.
Physical fields use [batch, channel, latitude, longitude]; mesh features use
[batch, node, channel]. FiLM is shared by encoder and decoder at each resolution.
Supply normalized statics [2, latitude, longitude] once at construction; batches
then need only state, month and CO2. Static pooling never runs in forward().
Optional transfer bypasses carry unnormalized features through fixed pooling or
interpolation. Independently, condition_transfers chooses whether learned mesh
transfers see FiLM-conditioned or raw features. Same-mesh refiners normally keep
an unnormalized skip path. The encoder_full_path_film ablation conditions the
encoder's skips too and removes its fixed down-transfer bypasses.
encoder_conditioned_pooling instead retains those fixed transfers, but pools
the same FiLM-conditioned features supplied to the learned encoder transfers.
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
        if calendar not in ("monthly", "day_hour"):
            raise ValueError("calendar must be monthly or day_hour")
        calendar_channels = 2 if calendar == "monthly" else 4
        # Fixed, already-pooled geography. Rebuilt from the run's preprocessing
        # when loading; moves with .to(device/dtype) but is not a learned weight.
        self.register_buffer(
            "static_fields", statics.detach().clone(), persistent=False
        )
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        # Static/month capacity is separate from the optional CO2 MLP.
        # Defaults preserve the original tensor shapes and RNG consumption.
        self.static = nn.Sequential(
            nn.Linear(2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 2 * width)
        )
        month_layers = [nn.Linear(calendar_channels, month_width)]
        for _ in range(month_depth - 1):
            month_layers.extend([nn.SiLU(), nn.Linear(month_width, month_width)])
        self.month = nn.Sequential(*month_layers)
        self.month_affine = nn.Sequential(nn.SiLU(), nn.Linear(month_width, 2 * width))
        # Keep the parameter layout even when CO2 is disabled, so switching it
        # off leaves every other initial weight unchanged for the same seed.
        if co2_hidden_width is None:
            # Original linear, post-SiLU CO2 shift: unchanged for old checkpoints.
            self.co2_shift = nn.Linear(1, width, bias=False)
        else:
            layers = [nn.Linear(1, co2_hidden_width), nn.SiLU()]
            for _ in range(co2_depth - 1):
                layers.extend(
                    [nn.Linear(co2_hidden_width, co2_hidden_width), nn.SiLU()]
                )
            layers.append(nn.Linear(co2_hidden_width, width))
            self.co2_shift = nn.Sequential(*layers)
        # Start with ordinary normalized features; learn the conditioning offsets.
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
        if batch_statics:  # reproduce the exact arithmetic of old checkpoints
            statics = statics.expand(month.shape[0], -1, -1)
        static_scale, static_shift = self.static(statics).chunk(2, dim=-1)
        month_scale, month_shift = self.month_affine(self.month(month)).chunk(2, dim=-1)
        scale = 1 + static_scale + month_scale[:, None, :]
        co2_shift = self.co2_shift(co2)[:, None, :] if self.include_co2 else None
        return scale, static_shift, month_shift[:, None, :], co2_shift

    def forward(self, features, month, co2, *, modulation=None):
        if modulation is None:
            modulation = self.modulation(month, co2, batch_statics=True)
        scale, static_shift, month_shift, co2_shift = modulation
        features = self.norm(features)
        features = features * scale
        features = features + static_shift + month_shift
        features = F.silu(features)
        # CO2 remains a separate additive branch AFTER SiLU, even with its MLP.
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
        sender, receiver = mapping.edge_set.sender, mapping.edge_set.receiver
        if mapping.metadata.get("kind") == "barycentric":
            column = mapping.metadata["weight_column"]
            weight = mapping.edge_set.edge_attr[:, column].clone()
        else:
            weight = torch.ones_like(sender, dtype=torch.float32)
        total = torch.zeros(self.n_target).scatter_add_(0, receiver, weight)
        # Normalize once for unmasked transfers. Empty support stays zero.
        weight = weight / total[receiver].masked_fill(total[receiver] == 0, 1)
        # Geometry is rebuilt by the loader, so it need not enlarge checkpoints.
        self.register_buffer("sender", sender.clone(), persistent=False)
        self.register_buffer("receiver", receiver.clone(), persistent=False)
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, values, *, source_mask=None, target_mask=None):
        weights = self.weight.to(values)[None, :, None]
        if source_mask is not None:
            weights = weights * source_mask[:, self.sender, None].to(values)
        messages = values[:, self.sender]
        # Excluded sources may contain NaNs. Multiplying NaN by zero is not enough.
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
    """Mix neighboring nodes with ECC, then mix channels with a residual MLP."""

    def __init__(self, width, edge_channels, mlp_ratio=2, *, mask_policy="support"):
        super().__init__()
        self.spatial = PaddedECC(
            width,
            width,
            edge_channels,
            width,
            residual=True,
            aggregation="mean",
            mask_policy=mask_policy,
        )
        self.mlp = None
        # A zero ratio is only needed to load older AEs that had no MLP.
        if mlp_ratio > 0:
            self.norm = nn.LayerNorm(width)
            self.mlp = nn.Sequential(
                nn.Linear(width, int(width * mlp_ratio)),
                nn.SiLU(),
                nn.Linear(int(width * mlp_ratio), width),
            )

    def forward(self, features, conditioned_features, mapping, node_mask=None):
        # ECC already adds the original features as its residual connection.
        features = self.spatial(
            conditioned_features,
            features,
            mapping,
            source_mask=node_mask,
            target_mask=node_mask,
        )
        if self.mlp is not None:
            features = features + self.mlp(self.norm(features))
            if node_mask is not None:
                features = features * (node_mask > 0).unsqueeze(-1)
        return features


class SpatialLatentNormalization(nn.Module):
    """Center/scale each sample and channel across its latent mesh nodes.

    No learned affine, batch statistics, or mean/scale side channel. Every node
    has equal weight, including ocean latent nodes; physical validity masks still
    govern the surrounding mesh transfers and reconstruction loss. A variance
    floor keeps constant channels finite (zero), rather than inventing a pattern.
    """

    def forward(self, latent):
        # Accumulate in float32 under mixed precision, but preserve float64 tests.
        values = (
            latent.float()
            if latent.dtype in (torch.float16, torch.bfloat16)
            else latent
        )
        centered = values - values.mean(dim=-2, keepdim=True)
        variance = centered.square().mean(dim=-2, keepdim=True)
        return (centered * variance.clamp_min(1e-8).rsqrt()).to(latent.dtype)


class Encoder(nn.Module):
    """Physical grid -> fine mesh -> coarse mesh -> latent channels."""

    def __init__(
        self,
        channels,
        geometry,
        *,
        statics,
        width=102,
        film_hidden_width=None,
        film_month_width=None,
        film_month_depth=2,
        film_co2_width=None,
        film_co2_depth=2,
        latent_channels=4,
        refiners=(6, 6, 4),
        co2_film_levels=(),
        condition_on_co2=True,
        calendar="monthly",
        refiner_mlp_ratio=2,
        residual_film_only=True,
        mask_policy="support",
        legacy_boolean_masks=False,
        transfer_bypass=False,
        condition_transfers=None,
        spatial_latent_normalization=False,
        full_path_film=False,
        conditioned_pooling=False,
        variational=False,
    ):
        super().__init__()
        if len(refiners) != len(geometry.meshes):
            raise ValueError("Supply one refiner count for each mesh")
        if refiner_mlp_ratio < 0 or (0 < refiner_mlp_ratio < 1 / width):
            raise ValueError("MLP width must be positive, or ratio zero for an old AE")
        self.geometry = geometry
        self.width, self.latent_channels = width, latent_channels
        self.variational = bool(variational)
        if variational and spatial_latent_normalization:
            raise ValueError(
                "A Gaussian posterior cannot use hard latent normalization"
            )
        self.film_hidden_width = (
            width if film_hidden_width is None else film_hidden_width
        )
        self.film_month_width = (
            self.film_hidden_width if film_month_width is None else film_month_width
        )
        self.film_month_depth = film_month_depth
        self.film_co2_width = film_co2_width
        self.film_co2_depth = film_co2_depth
        self.spatial_latent_normalization = bool(spatial_latent_normalization)
        self.latent_norm = (
            SpatialLatentNormalization()
            if spatial_latent_normalization
            else nn.Identity()
        )
        self.refiner_counts = tuple(refiners)
        self.refiner_mlp_ratio = refiner_mlp_ratio
        # This ablation puts FiLM on the entire encoder path: learned-only down
        # transfers, and conditioned skips as well as updates inside refiners.
        # The decoder can independently retain its unnormalized bypasses.
        self.full_path_film = bool(full_path_film)
        self.conditioned_pooling = bool(conditioned_pooling)
        if self.conditioned_pooling and self.full_path_film:
            raise ValueError("Conditioned pooling requires the encoder's fixed bypass")
        if self.full_path_film:
            residual_film_only = False
            transfer_bypass = False
            condition_transfers = True
        # Preserve the historical False behavior when full_path_film is disabled.
        self.residual_film_only = residual_film_only
        # 'legacy' exists only to reproduce the masks used by older checkpoints.
        self.mask_policy = mask_policy
        self.legacy_boolean_masks = bool(legacy_boolean_masks)
        if legacy_boolean_masks and mask_policy != "legacy":
            raise ValueError("legacy_boolean_masks requires mask_policy='legacy'")
        if transfer_bypass and (not residual_film_only or mask_policy != "support"):
            raise ValueError(
                "Transfer bypasses require residual FiLM and support masks"
            )
        self.transfer_bypass = bool(transfer_bypass)
        # Separate choices: fixed bypass and conditioning of the learned transfer.
        # None preserves existing constructors: conditioned with a bypass, raw
        # without one. Same-mesh refiners keep FiLM in all modern variants.
        self.condition_transfers = (
            self.transfer_bypass
            if condition_transfers is None
            else bool(condition_transfers)
        )
        if self.conditioned_pooling and not (
            self.transfer_bypass and self.condition_transfers
        ):
            raise ValueError("Conditioned pooling requires bypasses and transfer FiLM")
        self.co2_film_levels = tuple(co2_film_levels)
        self.condition_on_co2 = bool(condition_on_co2)
        self.calendar = calendar
        n_levels = len(geometry.meshes) + 1  # physical grid plus each mesh
        if any(i < 0 or i >= n_levels for i in co2_film_levels):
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
        # Grid FiLM (index 0) is used by the conditioned grid-to-mesh correction.
        # The refiner-only variant leaves this conditioner unused, as before.
        self.static_pools = nn.ModuleList([MeanPool(m) for m in geometry.down_maps])
        # Geography is fixed for the run. Pool it once, before any batches arrive.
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
                    calendar=calendar,
                    include_co2=condition_on_co2
                    and (not co2_film_levels or level in co2_film_levels),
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
                    mask_policy=mask_policy,
                )
            )
            if self.transfer_bypass:
                self.down_bypass.append(FixedTransfer(mapping))
                # Begin as fixed mean-pooling; learn a correction from there.
                nn.init.zeros_(self.down[-1].out_proj.weight)
                nn.init.zeros_(self.down[-1].out_proj.bias)
            edges = geometry.neighbor_maps[level].edge_set.edge_attr_dim
            self.refiners.append(
                nn.ModuleList(
                    [
                        RefinementBlock(
                            width, edges, refiner_mlp_ratio, mask_policy=mask_policy
                        )
                        for _ in range(refiners[level])
                    ]
                )
            )

        # Keep the existing projection as the posterior mean. This second head
        # predicts a separate variance at every latent node/channel. A small
        # initial SD (exp(-2)) avoids starting reconstruction with unit noise.
        if self.variational:
            self.log_variance_projection = nn.Linear(width, latent_channels)
            nn.init.zeros_(self.log_variance_projection.weight)
            nn.init.constant_(self.log_variance_projection.bias, -4.0)

    def forward(self, state, month, co2, *, node_mask=None, return_distribution=False):
        # Validity can vary between samples; unlike geography, these masks are dynamic.
        masks = [None] * len(self.film)
        if node_mask is not None:
            original_boolean = (
                self.legacy_boolean_masks and node_mask.dtype == torch.bool
            )
            masks[0] = node_mask.flatten(1).to(
                torch.float32 if original_boolean else state.dtype
            )
            for level, pool in enumerate(self.static_pools):
                masks[level + 1] = pool(masks[level][..., None])[..., 0]
                if level == 0 and (self.mask_policy == "support" or original_boolean):
                    # Any wet grid cell activates a finest-mesh node, matching
                    # the refactor branch, and frozen's Boolean scatter-add.
                    # Explicit float masks retain fractional legacy pooling.
                    masks[level + 1] = (masks[level + 1] > 0).to(masks[0].dtype)

        # Missing inputs cannot contribute NaNs to convolution.
        features = torch.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        features = features.permute(0, 2, 3, 1).flatten(1, 2)
        features = self.input_projection(features)
        features = features + self.position(self.grid_xyz.to(features))[None]

        # Reuse each level's conditioning for both refiners and the next transfer.
        condition_once = self.residual_film_only or self.full_path_film
        terms = (
            [film.modulation(month, co2) for film in self.film]
            if condition_once and self.condition_transfers
            else None
        )
        for level, convolution in enumerate(self.down):
            bypass = None
            if self.transfer_bypass and not self.conditioned_pooling:
                bypass = self.down_bypass[level](
                    features, source_mask=masks[level], target_mask=masks[level + 1]
                )
            if self.condition_transfers and condition_once:
                features = self.film[level](
                    features, month, co2, modulation=terms[level]
                )
            elif not self.residual_film_only:
                features = self.film[level](features, month, co2)
            if self.conditioned_pooling:
                # Both transfer branches receive the SAME conditioned tensor.
                # Same-mesh refiner skips and all decoder paths stay unchanged.
                bypass = self.down_bypass[level](
                    features, source_mask=masks[level], target_mask=masks[level + 1]
                )
            features = convolution(
                features,
                None,
                self.geometry.down_maps[level],
                source_mask=masks[level],
                target_mask=masks[level + 1],
            )
            if bypass is not None:
                features = bypass + features
            film = self.film[level + 1]
            modulation = None
            if condition_once and self.refiners[level]:
                modulation = (
                    terms[level + 1]
                    if terms is not None
                    else film.modulation(month, co2)
                )
            for block in self.refiners[level]:
                conditioned = film(features, month, co2, modulation=modulation)
                if self.full_path_film:
                    # No raw feature skip around this encoder's normalization.
                    features = conditioned
                features = block(
                    features,
                    conditioned,
                    self.geometry.neighbor_maps[level],
                    masks[level + 1],
                )
        # Normalize only the bottleneck. All transfer/refiner bypasses stay raw.
        mean = self.latent_norm(self.latent_projection(features))
        if return_distribution:
            if not self.variational:
                raise ValueError("Construct the autoencoder with variational=True")
            # Bounds keep exp(log_variance) finite in float32; these are numerical
            # limits, not a constraint to give every sample unit latent variance.
            log_variance = self.log_variance_projection(features).clamp(-20, 10)
            return mean, log_variance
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
        width=102,
        film_hidden_width=None,
        film_month_width=None,
        film_month_depth=2,
        film_co2_width=None,
        film_co2_depth=2,
        latent_channels=4,
        refiners=(6, 6, 4),
        co2_film_levels=(),
        condition_on_co2=True,
        calendar="monthly",
        refiner_mlp_ratio=2,
        residual_film_only=True,
        film=None,
        mask_policy="support",
        legacy_boolean_masks=False,
        transfer_bypass=False,
        condition_transfers=None,
    ):
        super().__init__()
        if len(refiners) != len(geometry.meshes):
            raise ValueError("Supply one refiner count for each mesh")
        if refiner_mlp_ratio < 0 or (0 < refiner_mlp_ratio < 1 / width):
            raise ValueError("MLP width must be positive, or ratio zero for an old AE")
        self.geometry = geometry
        self.residual_film_only = residual_film_only
        self.mask_policy = mask_policy
        self.legacy_boolean_masks = bool(legacy_boolean_masks)
        if legacy_boolean_masks and mask_policy != "legacy":
            raise ValueError("legacy_boolean_masks requires mask_policy='legacy'")
        if transfer_bypass and (not residual_film_only or mask_policy != "support"):
            raise ValueError(
                "Transfer bypasses require residual FiLM and support masks"
            )
        self.transfer_bypass = bool(transfer_bypass)
        self.condition_transfers = (
            self.transfer_bypass
            if condition_transfers is None
            else bool(condition_transfers)
        )
        self.grid_shape, self.channels = tuple(grid_shape), channels
        self.co2_film_levels = tuple(co2_film_levels)
        self.condition_on_co2 = bool(condition_on_co2)
        self.calendar = calendar
        n_levels = len(geometry.meshes) + 1
        if any(i < 0 or i >= n_levels for i in co2_film_levels):
            raise ValueError("CO2 FiLM level is outside the hierarchy")
        # Sharing encoder.film also reuses its pooled geography; no second pooling.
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
                        calendar=calendar,
                        include_co2=condition_on_co2
                        and (not co2_film_levels or level in co2_film_levels),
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
                    mask_policy=mask_policy,
                )
            )
            if self.transfer_bypass:
                self.up_bypass.append(FixedTransfer(mapping))
                # Begin as fixed interpolation, including the final mesh-to-grid step.
                nn.init.zeros_(self.up[-1].out_proj.weight)
                nn.init.zeros_(self.up[-1].out_proj.bias)
            edges = geometry.neighbor_maps[level].edge_set.edge_attr_dim
            self.refiners.append(
                nn.ModuleList(
                    [
                        RefinementBlock(
                            width, edges, refiner_mlp_ratio, mask_policy=mask_policy
                        )
                        for _ in range(refiners[level])
                    ]
                )
            )

    def forward(self, latent, month, co2, *, node_mask=None):
        masks = [None] * len(self.film)
        if node_mask is not None:
            original_boolean = (
                self.legacy_boolean_masks and node_mask.dtype == torch.bool
            )
            masks[0] = node_mask.flatten(1).to(
                torch.float32 if original_boolean else latent.dtype
            )
            for level, pool in enumerate(self.static_pools):
                masks[level + 1] = pool(masks[level][..., None])[..., 0]
                if level == 0 and (self.mask_policy == "support" or original_boolean):
                    # Use exactly the same wet support as the encoder.
                    masks[level + 1] = (masks[level + 1] > 0).to(masks[0].dtype)

        features = self.latent_expand(latent)
        for step, convolution in enumerate(self.up):
            level = len(self.up) - step - 1  # walk from coarsest mesh to finest
            film = self.film[level + 1]
            modulation = None
            if (self.residual_film_only and self.condition_transfers) or (
                self.residual_film_only and self.refiners[step]
            ):
                modulation = film.modulation(month, co2)
            for block in self.refiners[step]:
                conditioned = film(features, month, co2, modulation=modulation)
                features = block(
                    features,
                    conditioned,
                    self.geometry.neighbor_maps[level],
                    masks[level + 1],
                )
            bypass = None
            if self.transfer_bypass:
                bypass = self.up_bypass[step](
                    features, source_mask=masks[level + 1], target_mask=masks[level]
                )
            if self.condition_transfers and self.residual_film_only:
                features = film(features, month, co2, modulation=modulation)
            elif not self.residual_film_only:
                features = film(features, month, co2)
            features = convolution(
                features,
                None,
                self.geometry.up_maps[level],
                source_mask=masks[level + 1],
                target_mask=masks[level],
            )
            if bypass is not None:
                features = bypass + features
        if not self.residual_film_only:
            features = self.film[0](features, month, co2)
        fields = self.output_projection(features)
        return fields.reshape(latent.shape[0], *self.grid_shape, self.channels).permute(
            0, 3, 1, 2
        )


class LinearLatentClimate(nn.Module):
    """One learned latent center plus a CO2 direction, shared by every month.

    CO2 uses the AE preprocessor's normalized units. Outputs use the RAW latent
    units added AFTER residual denormalization. There are no monthly centers.
    The training script teaches this baseline to decode into mean climate.
    """

    def __init__(self, nodes, channels):
        super().__init__()
        self.intercept = nn.Parameter(torch.zeros(nodes, channels))
        self.slope = nn.Parameter(torch.zeros(nodes, channels))

    def forward(self, co2):
        if co2.ndim != 2 or co2.shape[1] != 1:
            raise ValueError("Supply normalized CO2 as [batch, 1]")
        return self.intercept[None] + co2.reshape(-1, 1, 1) * self.slope[None]


class Autoencoder(nn.Module):
    """An encoder and decoder with shared FiLM and separate spatial/MLP weights.

    encoder_full_path_film normalizes the whole encoder path and removes its fixed
    down-transfer bypasses. Decoder behavior still follows residual_film_only,
    transfer_bypass and condition_transfers; old models keep their original paths.
    encoder_conditioned_pooling keeps fixed down-transfers but pools conditioned
    features. It leaves the refiner skips and decoder unchanged.
    legacy_boolean_masks restores frozen's dtype-dependent first mask pool for
    imported models and controlled legacy-mask training experiments. For a new
    Boolean-mask experiment, physical decoding must also use Boolean masks.
    variational adds a diagonal-Gaussian encoder head. encode()/forward() always
    use its mean, including in training mode. sample_reconstruction() explicitly
    samples the posterior for VAE training and returns its mean/log variance.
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
        width=102,
        film_hidden_width=None,
        film_month_width=None,
        film_month_depth=2,
        film_co2_width=None,
        film_co2_depth=2,
        latent_channels=4,
        refiners=(6, 6, 4),
        co2_film_levels=(),
        condition_on_co2=True,
        latent_climate=False,
        calendar="monthly",
        refiner_mlp_ratio=2,
        residual_film_only=True,
        mask_aware=False,
        mask_policy="support",
        legacy_boolean_masks=False,
        transfer_bypass=False,
        condition_transfers=None,
        spatial_latent_normalization=False,
        encoder_full_path_film=False,
        encoder_conditioned_pooling=False,
        variational=False,
    ):
        super().__init__()
        if variational and latent_climate:
            raise ValueError(
                "Variational latents cannot use the additive climate latent"
            )
        if spatial_latent_normalization and latent_climate:
            raise ValueError(
                "Spatially normalized latents cannot use an additive climate latent"
            )
        self.preprocessor = preprocessor
        if latent_normalizer is None:
            latent_normalizer = (
                LatentNormalizer.identity()
                if spatial_latent_normalization
                else LatentNormalizer()
            )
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
            co2_film_levels=co2_film_levels,
            condition_on_co2=condition_on_co2,
            calendar=calendar,
            refiner_mlp_ratio=refiner_mlp_ratio,
            residual_film_only=residual_film_only,
            mask_policy=mask_policy,
            legacy_boolean_masks=legacy_boolean_masks,
            transfer_bypass=transfer_bypass,
            condition_transfers=condition_transfers,
            spatial_latent_normalization=spatial_latent_normalization,
            full_path_film=encoder_full_path_film,
            conditioned_pooling=encoder_conditioned_pooling,
            variational=variational,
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
            co2_film_levels=co2_film_levels,
            condition_on_co2=condition_on_co2,
            calendar=calendar,
            refiner_mlp_ratio=refiner_mlp_ratio,
            residual_film_only=residual_film_only,
            film=self.encoder.film,
            mask_policy=mask_policy,
            legacy_boolean_masks=legacy_boolean_masks,
            transfer_bypass=transfer_bypass,
            condition_transfers=condition_transfers,
        )
        self.mask_aware = bool(mask_aware)
        self.climate_latent = (
            LinearLatentClimate(geometry.meshes[-1].n_nodes, latent_channels)
            if latent_climate
            else None
        )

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
        return fields, mean, log_variance

    def decode(self, latent, month, co2, *, node_mask=None):
        # With a climate center, encode() returns the raw RESIDUAL. Public
        # ClimateModel.decode first undoes its fitted residual normalization:
        # r = z * sigma_r + mu_r. Add the climate baseline exactly once here.
        if self.climate_latent is not None:
            latent = latent + self.climate_latent(co2)
        return self.decoder(latent, month, co2, node_mask=node_mask)

    def forward(self, state, month, co2, *, node_mask=None):
        if self.mask_aware and node_mask is None:
            node_mask = torch.isfinite(state[:, 0])
        latent = self.encode(state, month, co2, node_mask=node_mask)
        fields = self.decode(latent, month, co2, node_mask=node_mask)
        return fields, latent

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
        if not np.allclose(fields.lat, grid_lat, atol=1e-5) or not np.allclose(
            fields.lon, grid_lon, atol=1e-5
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


class CoupledAutoencoder(nn.Module):
    """Two independent AEs for the historical paired-training workflow."""

    def __init__(
        self,
        atmosphere_channels,
        ocean_channels,
        geometry,
        grid_shape,
        *,
        statics,
        width=102,
        latent_channels=4,
        refiners=(6, 6, 4),
        co2_film_levels=(),
        condition_on_co2=True,
        calendar="monthly",
        ocean_mask_aware=False,
        refiner_mlp_ratio=2,
        residual_film_only=True,
        mask_policy="support",
    ):
        super().__init__()
        self.atmosphere = Autoencoder(
            atmosphere_channels,
            geometry,
            grid_shape,
            statics=statics,
            width=width,
            latent_channels=latent_channels,
            refiners=refiners,
            co2_film_levels=co2_film_levels,
            condition_on_co2=condition_on_co2,
            calendar=calendar,
            refiner_mlp_ratio=refiner_mlp_ratio,
            residual_film_only=residual_film_only,
            mask_policy=mask_policy,
        )
        self.ocean = Autoencoder(
            ocean_channels,
            geometry,
            grid_shape,
            statics=statics,
            width=width,
            latent_channels=latent_channels,
            refiners=refiners,
            co2_film_levels=co2_film_levels,
            condition_on_co2=condition_on_co2,
            calendar=calendar,
            refiner_mlp_ratio=refiner_mlp_ratio,
            residual_film_only=residual_film_only,
            mask_aware=ocean_mask_aware,
            mask_policy=mask_policy,
        )
