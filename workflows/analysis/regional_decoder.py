"""Exact regional decoding for diagnostics, without allocating full-grid features.

Only the final mesh-to-grid map is cropped. Mesh propagation and its land masks
remain global. No trained weights or on-disk models are changed. Callers verify
the result against the ordinary full-grid decoder before collecting diagnostics.
"""

from copy import copy, deepcopy
from dataclasses import replace
import numpy as np
import torch
from torch import nn
from monthly_diffusion.autoencoder import FixedTransfer


class RegionalTransfer(nn.Module):
    def __init__(self, convolution, mapping, cells):
        super().__init__()
        self.convolution, self.mapping, self.cells = convolution, mapping, cells

    def forward(self, features, target, mapping, *, source_mask=None, target_mask=None):
        return self.convolution(
            features,
            target,
            self.mapping,
            source_mask=source_mask,
            target_mask=None if target_mask is None else target_mask[:, self.cells],
        )


class RegionalBypass(nn.Module):
    def __init__(self, mapping, cells):
        super().__init__()
        self.transfer, self.cells = FixedTransfer(mapping), cells

    def forward(self, features, *, source_mask=None, target_mask=None):
        return self.transfer(
            features,
            source_mask=source_mask,
            target_mask=None if target_mask is None else target_mask[:, self.cells],
        )


def crop_decoder(autoencoder, cells):
    """Adapt this in-memory AE for decode-only use; return its cropped preprocessor.

    The original full-grid mask must still be passed to decode(). Static mask
    pooling uses the original global graph. Do not subsequently encode with this
    analysis-only instance, since its shared grid FiLM geography is now cropped.
    """
    decoder = autoencoder.decoder
    shape = decoder.grid_shape
    cells = torch.as_tensor(cells, dtype=torch.long)
    mapping = decoder.geometry.up_maps[0]
    reverse = torch.full((mapping.n_target,), -1, dtype=torch.long)
    reverse[cells] = torch.arange(len(cells))
    edges = mapping.edge_set
    use = reverse[edges.receiver] >= 0
    target = mapping.target
    target = replace(
        target,
        xyz=target.xyz[cells],
        lat=target.lat[cells],
        lon=target.lon[cells],
        area=None if target.area is None else target.area[cells],
        mask=None if target.mask is None else target.mask[cells],
    )
    edges = replace(
        edges,
        sender=edges.sender[use],
        receiver=reverse[edges.receiver[use]],
        edge_attr=edges.edge_attr[use],
    )
    reduced = replace(mapping, target=target, edge_set=edges)
    decoder.up[-1] = RegionalTransfer(decoder.up[-1], reduced, cells)
    if decoder.transfer_bypass:
        decoder.up_bypass[-1] = RegionalBypass(reduced, cells)
    decoder.film[0].static_fields = decoder.film[0].static_fields[:, cells].clone()
    decoder.grid_shape = (1, len(cells))
    if autoencoder.preprocessor is None:
        return None
    preprocessor = copy(autoencoder.preprocessor)
    preprocessor.stats = deepcopy(preprocessor.stats)
    for stats in preprocessor.stats.values():
        for name in (
            "center",
            "std",
            "mask",
            "data_mask",
            "constant_mask",
            "constant_value",
        ):
            if name not in stats:
                continue
            value = np.asarray(stats[name])
            if value.ndim == 1 and value.shape[0] == shape[0]:
                value = value[:, None]
            stats[name] = (
                np.broadcast_to(value, shape).ravel()[cells.numpy()][None].copy()
            )
    if getattr(preprocessor, "ocean_support_mask", None) is not None:
        preprocessor.ocean_support_mask = np.asarray(
            preprocessor.ocean_support_mask
        ).ravel()[cells.numpy()][None]
    return preprocessor


class SSTBoxDecoder:
    """Exact physical SST indices from saved transition-normalized ocean latents.

    This CPU diagnostic keeps all mesh propagation global and crops only the
    final output grid. Construction verifies the crop against full-grid decoding
    on supplied examples. Only the in-memory analysis model is modified.
    """

    def __init__(self, ae, statics, support, examples, dates, ppm, batch_size=8):
        from workflows.analysis.enso_dynamics import BOXES

        self.ae, self.batch_size = ae.eval().cpu(), batch_size
        self.names = list(BOXES)
        self.channel = next(
            i for i, v in enumerate(ae.preprocessor.variables) if v.name == "sst"
        )
        self.mask = torch.as_tensor(
            np.asarray(ae.preprocessor.stats["sst"]["mask"]), dtype=torch.float32
        )
        support = support.reindex(lat=statics.lat, lon=statics.lon, fill_value=False)
        weights = []
        for lat_bounds, lon_bounds in BOXES.values():
            keep = (
                support
                & (support.lat >= lat_bounds[0])
                & (support.lat <= lat_bounds[1])
            )
            keep = (
                keep & (support.lon >= lon_bounds[0]) & (support.lon <= lon_bounds[1])
            )
            w = np.asarray(keep) * np.cos(np.deg2rad(statics.lat.values))[:, None]
            if w.sum() <= 0:
                raise ValueError("Empty SST box on diagnostic support")
            weights.append(w / w.sum())
        weights = np.stack(weights).reshape(len(weights), -1)
        self.cells = np.flatnonzero(np.any(weights > 0, axis=0))
        self.weights = torch.as_tensor(weights[:, self.cells], dtype=torch.float64)
        self.preprocessor = ae.preprocessor
        with torch.inference_mode():
            z, m, c = self._inputs(examples, dates, ppm)
            full = ae.decode(z, m, c, node_mask=self.mask[None].expand(len(z), -1, -1))
            full = ae.to_physical(full)[:, self.channel].flatten(1)[:, self.cells]
            self.preprocessor = crop_decoder(ae, self.cells)
            cropped = self._fields(z, m, c)
            torch.testing.assert_close(cropped, full, rtol=2e-5, atol=2e-5)
            self.crop_max_error = float((cropped - full).abs().max())

    def _inputs(self, values, dates, ppm):
        import xarray as xr
        from monthly_diffusion.rollout import month_features

        dates = xr.DataArray(np.asarray(dates, dtype="datetime64[ns]"), dims="time")
        forcing = xr.DataArray(
            np.broadcast_to(np.asarray(ppm), (len(dates),)).copy(), dims="time"
        )
        z = torch.as_tensor(values, dtype=torch.float32)
        z = self.ae.latent_normalizer.denormalize(z, months=dates.dt.month.values)
        calendar = month_features(dates)
        co2 = torch.as_tensor(
            self.preprocessor.encode_co2(forcing).values, dtype=torch.float32
        )[:, None]
        return z, calendar, co2

    def _fields(self, z, month, co2):
        value = self.ae.decode(
            z, month, co2, node_mask=self.mask[None].expand(len(z), -1, -1)
        )
        return self.preprocessor.decode_tensor(value, "ocean")[:, self.channel, 0]

    @torch.inference_mode()
    def __call__(self, values, dates, ppm):
        """Return [time, member, box] values in degrees Celsius."""
        values = np.asarray(values)
        count, members, nodes, channels = values.shape
        if len(dates) != count:
            raise ValueError("Latents and decoder calendar differ")
        z, m, c = self._inputs(
            values.reshape(-1, nodes, channels),
            np.repeat(dates, members),
            np.repeat(np.broadcast_to(ppm, (count,)), members),
        )
        result = []
        for start in range(0, len(z), self.batch_size):
            stop = start + self.batch_size
            field = self._fields(z[start:stop], m[start:stop], c[start:stop])
            if not torch.isfinite(field).all():
                raise FloatingPointError("Nonfinite SST on fixed ENSO support")
            result.append((field.double() @ self.weights.T).numpy())
        return np.concatenate(result).reshape(count, members, len(self.names))
