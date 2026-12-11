"""Physical encode/decode around the selected networks and fitted statistics."""

import numpy as np
import torch
import xarray as xr
from .rollout import co2_values, month_features
from .preprocessing import validate_fields, validate_units


class ClimateModel:
    def __init__(
        self,
        atmosphere,
        ocean,
        transition,
        *,
        preprocessor,
        statics,
        atmosphere_normalizer,
        ocean_normalizer,
        batch_size=4,
    ):
        self.autoencoder = torch.nn.Module()
        self.autoencoder.atmosphere = atmosphere
        self.autoencoder.ocean = ocean
        self.transition = transition
        self.preprocessor = preprocessor
        self.statics = statics
        self.device = next(atmosphere.parameters()).device
        self.geometry = atmosphere.encoder.geometry
        self.latent_normalizers = {
            "atmosphere": atmosphere_normalizer,
            "ocean": ocean_normalizer,
        }
        for component, network in (("atmosphere", atmosphere), ("ocean", ocean)):
            if network.preprocessor is None:
                network.preprocessor = preprocessor.for_component(component)
            network.latent_normalizer = self.latent_normalizers[component]
        self.names = {
            component: [
                v.name for v in preprocessor.variables if v.component == component
            ]
            for component in ("atmosphere", "ocean")
        }
        self.inference_batch_size = batch_size
        # Historical imported models decoded with float masks. Newly trained
        # Boolean-mask legacy AEs must explicitly retain their training dtype.
        self.ocean_decode_mask_dtype = torch.float32
        self.training_settings = {}
        self.stages = {}

    def _validate_pair(self, atmosphere, ocean):
        for component, ds in (("atmosphere", atmosphere), ("ocean", ocean)):
            validate_fields(ds, self.names[component], self.statics)
            validate_units(
                ds, [v for v in self.preprocessor.variables if v.component == component]
            )
        if not np.array_equal(atmosphere.time, ocean.time):
            raise ValueError(
                "Atmosphere/ocean timestamps must match exactly, including calendar"
            )

    @torch.no_grad()
    def encode(self, atmos=None, ocean=None, *, co2):
        """Physical states -> transition-normalized latents; omitted component -> None."""
        if not self.latent_normalizers:
            raise RuntimeError(
                "Train both stages or load a prepared model with fixed latent statistics"
            )
        self.autoencoder.eval()
        outputs = []
        for component, ds in (("atmosphere", atmos), ("ocean", ocean)):
            if ds is None:
                outputs.append(None)
                continue
            validate_fields(ds, self.names[component], self.statics)
            validate_units(
                ds, [v for v in self.preprocessor.variables if v.component == component]
            )
            months = month_features(ds.time).to(self.device)
            forcing = torch.tensor(
                self.preprocessor.encode_co2(co2_values(co2, ds.time)).values,
                dtype=torch.float32,
                device=self.device,
            )[:, None]
            latents = []
            batch = getattr(
                self,
                "inference_batch_size",
                self.training_settings.get("atmosphere", {}).get("batch_size", 4),
            )
            for start in range(0, len(ds.time), batch):
                physical = self.preprocessor.encode(
                    ds.isel(time=slice(start, start + batch)), component
                ).compute()
                values = np.stack(
                    [
                        physical[v].transpose("time", "lat", "lon").values
                        for v in self.names[component]
                    ],
                    1,
                )
                x = torch.from_numpy(values).to(self.device)
                node_mask = (
                    torch.isfinite(x[:, 0])
                    if getattr(self.autoencoder, component, None).mask_aware
                    else None
                )
                z = getattr(self.autoencoder, component).encode(
                    x,
                    months[start : start + batch],
                    forcing[start : start + batch],
                    node_mask=node_mask,
                )
                latents.append(
                    self.latent_normalizers[component]
                    .normalize(z, months=ds.time.dt.month.values[start : start + batch])
                    .cpu()
                )
            geometry = getattr(self.autoencoder, component).encoder.geometry
            graph = geometry.meshes[-1]
            outputs.append(
                xr.DataArray(
                    torch.cat(latents).numpy(),
                    dims=("time", "node", "channel"),
                    coords={
                        "time": ds.time,
                        "node": np.arange(graph.n_nodes),
                        "channel": np.arange(
                            getattr(
                                self.autoencoder, component
                            ).encoder.latent_projection.out_features
                        ),
                        "node_lat": ("node", graph.lat.numpy()),
                        "node_lon": ("node", graph.lon.numpy()),
                    },
                    name=component,
                    attrs={
                        "coordinate_system": "fixed_transition_normalized",
                        "units": "1",
                    },
                )
            )
        return tuple(outputs)

    @torch.no_grad()
    def decode(self, atmos=None, ocean=None, *, co2):
        """Transition-normalized xarray latents -> masked physical-unit fields."""
        self.autoencoder.eval()
        outputs = []
        for component, z in (("atmosphere", atmos), ("ocean", ocean)):
            if z is None:
                outputs.append(None)
                continue
            with_member = "member" in z.dims
            dims = (
                ("time", "member", "node", "channel")
                if with_member
                else ("time", "node", "channel")
            )
            values = z.transpose(*dims).values
            members = z.sizes.get("member", 1)
            values = values.reshape(-1, *values.shape[-2:])
            month = month_features(z.time).repeat_interleave(members, 0).to(self.device)
            calendar_months = np.repeat(z.time.dt.month.values, members)
            forcing = torch.tensor(
                self.preprocessor.encode_co2(co2_values(co2, z.time)).values,
                dtype=torch.float32,
                device=self.device,
            ).repeat_interleave(members)[:, None]
            decoded = []
            batch = getattr(
                self,
                "inference_batch_size",
                self.training_settings.get("atmosphere", {}).get("batch_size", 4),
            )
            ocean_mask = None
            if component == "ocean" and self.autoencoder.ocean.mask_aware:
                # Prefer the train-fitted SST availability mask so training and
                # latent decoding use the same ocean support.  The LSM fallback
                # keeps the atomic wrapper usable with custom ocean variables.
                support = self.preprocessor.stats.get("sst", {}).get("mask")
                if support is None:
                    support = (1.0 - self.statics.lsm).clip(0.0, 1.0)
                ocean_mask = torch.as_tensor(
                    np.asarray(support),
                    dtype=self.ocean_decode_mask_dtype,
                    device=self.device,
                )
            for start in range(0, len(values), batch):
                latent = torch.as_tensor(
                    values[start : start + batch],
                    dtype=torch.float32,
                    device=self.device,
                )
                latent = self.latent_normalizers[component].denormalize(
                    latent, months=calendar_months[start : start + batch]
                )
                fields = getattr(self.autoencoder, component).decode(
                    latent,
                    month[start : start + batch],
                    forcing[start : start + batch],
                    node_mask=(
                        None
                        if ocean_mask is None
                        else ocean_mask[None].expand(len(latent), -1, -1)
                    ),
                )
                decoded.append(fields.cpu().numpy())
            values = np.concatenate(decoded).reshape(
                len(z.time),
                members,
                len(self.names[component]),
                len(self.statics.lat),
                len(self.statics.lon),
            )
            coords = dict(time=z.time, lat=self.statics.lat, lon=self.statics.lon)
            if with_member:
                coords["member"] = z.member
                fields = {
                    name: (("time", "member", "lat", "lon"), values[:, :, i])
                    for i, name in enumerate(self.names[component])
                }
            else:
                fields = {
                    name: (("time", "lat", "lon"), values[:, 0, i])
                    for i, name in enumerate(self.names[component])
                }
            outputs.append(
                self.preprocessor.decode(xr.Dataset(fields, coords=coords), component)
            )
        return tuple(outputs)

    def rollout(
        self, atmosphere=None, ocean=None, *, co2, members=1, seed=0, state=None
    ):
        """Return a latent Forecast iterator. Save its state_dict at restart boundaries."""
        from .rollout import Forecast

        return Forecast(
            self, atmosphere, ocean, co2=co2, members=members, seed=seed, state=state
        )
