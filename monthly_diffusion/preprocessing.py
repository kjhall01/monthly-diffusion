"""Physical transforms, variable specifications and fixed latent normalization."""

import logging
from dataclasses import dataclass
import numpy as np
import torch
import xarray as xr
from scipy.special import expit
from .rollout import validate_months

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variable:
    name: str
    component: str
    units: str = ""
    transform: str = "identity"
    scale: float = 1.0
    eps: float = 1.0e-6
    weight: float = 1.0  # Historical paired training only; component scripts ignore it.


def select_variables(names, component):
    """Keep the requested order; use known transforms or identity for a custom field.

    Pass a Variable instead of a name to override units or transform.
    """
    defaults = {variable.name: variable for variable in mdv1_variables()}
    selected = [
        (
            name
            if isinstance(name, Variable)
            else defaults.get(name, Variable(name, component))
        )
        for name in names
    ]
    if not selected or len({variable.name for variable in selected}) != len(selected):
        raise ValueError("Select at least one variable, with no duplicate names")
    if any(variable.component != component for variable in selected):
        raise ValueError(f"All selected variables must belong to {component}")
    return selected


def mdv1_variables():
    """Canonical names are model-facing; source adapters must rename explicitly."""
    atmosphere = [
        ("sfcWind", "m s^-1"),
        ("t2m", "K"),
        ("tcwv", "kg m^-2"),
        ("mtpr", "kg m^-2 s^-1"),
        ("mslp", "Pa"),
        ("olr", "W m^-2"),
        ("z500", "m^2 s^-2"),
        ("tau300_700", "m^2 s^-2"),
        ("t850", "K"),
        ("t500", "K"),
        ("u200", "m s^-1"),
        ("v200", "m s^-1"),
        ("u50", "m s^-1"),
        ("ssrd", "W m^-2"),
        ("tau_x", "N m^-2"),
        ("tau_y", "N m^-2"),
    ]
    ocean = [
        ("sst", "degrees C"),
        ("ssh", "m"),
        ("sss", "psu"),
        ("mld", "m"),
        ("sic", "dimensionless"),
        ("d20", "m"),
        ("ohc300", "J m^-2"),
        ("ohc700_minus_ohc300", "J m^-2"),
    ]
    scales = dict(sfcWind=5.0, tcwv=10.0, mtpr=1.0e-5, ssrd=100.0, mld=5.0, d20=50.0)
    result = []
    for component, fields in (("atmosphere", atmosphere), ("ocean", ocean)):
        for name, units in fields:
            result.append(
                Variable(
                    name,
                    component,
                    units,
                    (
                        "logit"
                        if name == "sic"
                        else "softplus_inverse" if name in scales else "identity"
                    ),
                    scales.get(name, 1.0),
                    1.0e-4 if name == "sic" else 1.0e-6,
                    1.0,
                )
            )
    return result


def transform(x, spec):
    if spec.transform == "identity":
        return x
    if spec.transform == "log1p":
        return np.log1p(x / spec.scale)
    if spec.transform == "softplus_inverse":
        y = (
            (x / spec.scale).clip(min=spec.eps)
            if isinstance(x, xr.DataArray)
            else np.maximum(x / spec.scale, spec.eps)
        )
        return y + np.log(-np.expm1(-y))
    if spec.transform == "logit":
        y = (
            x.clip(min=spec.eps, max=1 - spec.eps)
            if isinstance(x, xr.DataArray)
            else np.clip(x, spec.eps, 1 - spec.eps)
        )
        return np.log(y) - np.log1p(-y)
    raise ValueError(f"Unknown transform {spec.transform}")


def inverse_transform(y, spec):
    if spec.transform == "identity":
        return y
    if spec.transform == "log1p":
        return spec.scale * np.expm1(y)
    if spec.transform == "softplus_inverse":
        # NaNs encode unavailable cells, not numerical failures of softplus.
        with np.errstate(invalid="ignore"):
            return spec.scale * np.logaddexp(0.0, y)
    if spec.transform == "logit":
        return (
            xr.apply_ufunc(expit, y, dask="allowed")
            if isinstance(y, xr.DataArray)
            else expit(y)
        )
    raise ValueError(f"Unknown transform {spec.transform}")


class Preprocessor:
    """Selected physical transforms, annual zonal centers and scalar residual scales.

    Finite constant cells are retained, including sea ice zeros and ones. Each
    variable retains its own validity mask. Missing cells are zero-filled only
    at the encoder boundary and excluded from the reconstruction loss.
    """

    def __init__(
        self,
        variables,
        centering="annual_zonal",
        ocean_support="per_variable",
        *,
        co2_transform="log_ratio",
        co2_reference_ppm=280.0,
        gridpoint_scaling="local",
        mask_constant_cells=False,
    ):
        if (
            centering != "annual_zonal"
            or ocean_support != "per_variable"
            or gridpoint_scaling != "local"
            or mask_constant_cells
            or co2_transform != "log_ratio"
        ):
            raise ValueError(
                "The release uses annual zonal centering, unweighted shared scaling, per-variable masks and log CO2"
            )
        if not np.isfinite(co2_reference_ppm) or co2_reference_ppm <= 0:
            raise ValueError("CO2 reference must be positive and finite")
        self.variables, self.centering, self.stats = variables, centering, {}
        self.ocean_support, self.ocean_support_mask = ocean_support, None
        self.gridpoint_scaling, self.mask_constant_cells = "local", False
        self.keep_constant_variables = ()
        self.co2_transform, self.co2_reference_ppm = co2_transform, float(
            co2_reference_ppm
        )

    def encode_co2(self, ppm):
        """Physical ppm -> the AE's conditioning coordinate, saved with the model.

        log_ratio is exactly ln(ppm / reference), without further standardization.
        Checkpoints predating this option retain their standardized-ppm behavior.
        Accepts numpy arrays/scalars, xarray DataArrays, and Torch tensors.
        """
        if getattr(self, "co2_transform", "standardized") == "standardized":
            return (ppm - self.co2_mean) / self.co2_std
        if isinstance(ppm, torch.Tensor):
            if not torch.all(torch.isfinite(ppm) & (ppm > 0)):
                raise ValueError("Log CO2 conditioning requires positive, finite ppm")
            return torch.log(ppm / self.co2_reference_ppm)
        values = np.asarray(ppm)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("Log CO2 conditioning requires positive, finite ppm")
        return np.log(ppm / self.co2_reference_ppm)

    def for_component(self, component):
        """Take one component's fitted transforms from an older combined model."""
        from copy import deepcopy

        result = deepcopy(self)
        result.variables = [
            variable for variable in self.variables if variable.component == component
        ]
        result.keep_constant_variables = tuple(
            name
            for name in getattr(self, "keep_constant_variables", ())
            if name in {v.name for v in result.variables}
        )
        result.stats = {
            variable.name: result.stats[variable.name] for variable in result.variables
        }
        if result.stats:
            # Combined exports may contain different normalization for each AE.
            first = next(iter(result.stats.values()))
            result.centering = first.get(
                "normalization",
                "annual_zonal" if np.ndim(first["center"]) else "global",
            )
            if result.centering == "gridpoint":
                result.gridpoint_std_floor = first["std_floor_fraction"]
            if result.centering in ("gridpoint", "annual_zonal"):
                result.gridpoint_scaling = first.get("scaling", "local")
            result.mask_constant_cells = "constant_mask" in first
        return result

    def save(self, path):
        from .checkpoints import atomic_save

        atomic_save(self, path)

    @classmethod
    def load(cls, path):
        from .checkpoints import load_checkpoint

        result = load_checkpoint(path)
        if not isinstance(result, cls):
            raise TypeError("This file does not contain fitted preprocessing")
        return result

    def mask_ocean(self, ds):
        """Apply fixed TRAINING SST support; preserve all additional NaNs.

        Physical zeros are never manufactured. Missing normalized values are
        zero-filled only at the encoder boundary, and excluded from the loss.
        This also accepts raw evaluation fields on the checkpoint's grid.
        """
        # Older serialized preprocessors have neither attribute.
        if getattr(self, "ocean_support", "per_variable") != "sst":
            return ds
        if self.ocean_support_mask is None:
            raise RuntimeError("Fit training SST support before masking ocean data")
        for coord in ("lat", "lon"):
            if not np.array_equal(ds[coord], self.ocean_support_mask[coord]):
                raise ValueError("Ocean support grid differs from input data")
        return ds.where(self.ocean_support_mask)

    def fit(self, atmosphere, ocean, statics, co2):
        """Inputs MUST already be restricted to training times; no split inference."""
        self._fit({"atmosphere": atmosphere, "ocean": ocean}, statics, co2)

    def fit_component(self, fields, component, statics, co2):
        """Fit one AE's statistics without reading or preparing the other component."""
        if component not in ("atmosphere", "ocean") or any(
            spec.component != component for spec in self.variables
        ):
            raise ValueError("All variables must belong to the supplied component")
        self._fit({component: fields}, statics, co2)

    def _fit(self, datasets, statics, co2):
        if self.stats:
            raise RuntimeError("Preprocessing is already fitted")
        for spec in self.variables:
            ds = datasets[spec.component]
            raw = ds[spec.name].astype("float64").where(np.isfinite(ds[spec.name]))
            x = transform(raw, spec)
            # Annual zonal center, then one UNWEIGHTED residual std per variable.
            # Area weights belong in the loss, not in this fitted scale.
            center = x.mean(("time", "lon"), skipna=True).fillna(0.0).compute()
            scale = float((x - center).std(skipna=True, ddof=0).compute())
            if not np.isfinite(scale):
                raise ValueError(f"No finite training values for {spec.name}")
            self.stats[spec.name] = dict(
                center=center,
                std=max(scale, 1.0e-6),
                mask=np.isfinite(ds[spec.name]).any("time").compute(),
                attrs=dict(ds[spec.name].attrs),
            )
        self.co2_mean, self.co2_std = float(co2.mean()), max(float(co2.std()), 1.0e-6)
        self.topo_mean, self.topo_std = float(statics.phi_s.mean()), max(
            float(statics.phi_s.std()), 1.0e-6
        )
        self.training_times = next(iter(datasets.values())).time.values.copy()
        self.training_co2 = co2.copy(deep=True)
        self.source_attrs = {name: dict(ds.attrs) for name, ds in datasets.items()}

    def encode(self, ds, component):
        if component == "ocean":
            ds = self.mask_ocean(ds)
        out = {}
        for spec in self.variables:
            if spec.component == component:
                s = self.stats[spec.name]
                out[spec.name] = (
                    (transform(ds[spec.name], spec) - s["center"]) / s["std"]
                ).astype("float32")
                if s.get("normalization") in ("gridpoint", "annual_zonal"):
                    # Also mask validation/future cells with insufficient TRAINING
                    # support. Store this per variable for mixed-component exports.
                    out[spec.name] = out[spec.name].where(s["mask"])
        return xr.Dataset(out)

    def decode(self, ds, component, *, mask=True):
        out = {}
        for spec in self.variables:
            if spec.component == component:
                s = self.stats[spec.name]
                field = inverse_transform(ds[spec.name] * s["std"] + s["center"], spec)
                if mask:
                    if "constant_mask" in s:
                        field = xr.where(s["constant_mask"], s["constant_value"], field)
                    field = field.where(s.get("data_mask", s["mask"]))
                out[spec.name] = field.transpose(*ds[spec.name].dims)
                out[spec.name].attrs = s["attrs"]
                out[spec.name].attrs.setdefault("units", spec.units)
        result = xr.Dataset(out)
        return self.mask_ocean(result) if mask and component == "ocean" else result

    def static_tensor(self, ds):
        # Original data specification orders topography first, LSM second.
        array = np.stack(
            [((ds.phi_s - self.topo_mean) / self.topo_std).values, ds.lsm.values]
        )
        if not np.isfinite(array).all():
            raise ValueError("Static fields must be finite")
        return torch.from_numpy(array.astype("float32"))

    def decode_tensor(self, values, component, *, mask=True, time=None):
        """Undo normalization and nonlinear transforms on [batch, channel, lat, lon].

        This uses Torch on the input device, including MPS. Physical RMSE must
        compare this result with the ORIGINAL targets, before transform clipping.
        """
        variables = [
            variable for variable in self.variables if variable.component == component
        ]
        if values.ndim != 4 or values.shape[1] != len(variables):
            raise ValueError("Expected [batch, selected variable, latitude, longitude]")
        fields = []
        for index, variable in enumerate(variables):
            stats = self.stats[variable.name]
            center = torch.as_tensor(
                np.asarray(stats["center"]), device=values.device, dtype=values.dtype
            )
            if center.ndim == 1:
                center = center[:, None]
            scale = torch.as_tensor(
                np.asarray(stats["std"]), device=values.device, dtype=values.dtype
            )
            field = values[:, index] * scale + center
            if variable.transform == "log1p":
                field = variable.scale * torch.expm1(field)
            elif variable.transform == "softplus_inverse":
                field = variable.scale * torch.logaddexp(field, torch.zeros_like(field))
            elif variable.transform == "logit":
                field = torch.sigmoid(field)
            elif variable.transform != "identity":
                raise ValueError(f"Unknown transform {variable.transform}")
            if mask:
                if "constant_mask" in stats:
                    constant = torch.as_tensor(
                        np.asarray(stats["constant_mask"]),
                        device=values.device,
                        dtype=torch.bool,
                    )
                    physical_value = torch.as_tensor(
                        np.asarray(stats["constant_value"]),
                        device=values.device,
                        dtype=values.dtype,
                    )
                    field = torch.where(constant, physical_value, field)
                support = stats.get("data_mask", stats["mask"])
                if (
                    component == "ocean"
                    and getattr(self, "ocean_support", "per_variable") == "sst"
                ):
                    support = support & self.ocean_support_mask
                support = torch.as_tensor(
                    np.asarray(support), device=values.device, dtype=torch.bool
                )
                field = field.masked_fill(~support, float("nan"))
            fields.append(field)
        return torch.stack(fields, dim=1)


class LatentNormalizer:
    """One immutable training mean/std per channel, pooled over time and nodes."""

    @property
    def fitted(self):
        return hasattr(self, "mean") and hasattr(self, "std")

    def fit(self, values):
        if self.fitted:
            raise RuntimeError("Latent statistics are immutable once fitted")
        if values.ndim != 3 or not torch.isfinite(values).all():
            raise ValueError("Expected finite [time,node,channel] training means")
        # Copy to CPU BEFORE double casting: a combined MPS->CPU float64 transfer
        # can corrupt values. These are fitted statistics, not a network layer.
        statistics = values.detach().cpu().double()
        self.mean = statistics.mean((0, 1)).float()
        self.std = statistics.std((0, 1), correction=0).float().clamp_min(1.0e-4)
        return self

    def normalize(self, values, months=None):
        if not self.fitted:
            raise RuntimeError("Fit the training latent scaler first")
        return (values - self.mean.to(values)) / self.std.to(values)

    def denormalize(self, values, months=None):
        if not self.fitted:
            raise RuntimeError("Fit the training latent scaler first")
        return values * self.std.to(values) + self.mean.to(values)


def validate_fields(ds, names, grid=None, *, cadence="monthly"):
    if cadence == "monthly":
        validate_months(ds.time)
    elif cadence == "6h":
        from .rollout import validate_six_hourly

        validate_six_hourly(ds.time)
    else:
        raise ValueError("cadence must be monthly or 6h")
    for name in names:
        if set(ds[name].dims) != {"time", "lat", "lon"}:
            raise ValueError(
                f"{name} must have time, lat, lon dimensions; select a single training member"
            )
    for coord in ("lat", "lon"):
        if ds[coord].ndim != 1:
            raise ValueError(
                "The public physical-data API currently requires a regular lat/lon grid"
            )
        if grid is not None and not np.array_equal(
            ds[coord].values, grid[coord].values
        ):
            raise ValueError(f"{coord} does not match the prepared grid")


def normalized_unit_name(units):
    """Normalize accepted spellings only; do not convert physical values."""
    aliases = {
        "degrees C": "degC",
        "degree_Celsius": "degC",
        "degrees_Celsius": "degC",
        "dimensionless": "1",
        "fraction": "1",
    }
    return aliases.get(units, units).replace("^", "")


def validate_units(ds, specifications):
    """Accept notation aliases, never convert numerical values silently."""
    for spec in specifications:
        if not spec.units:
            continue
        actual = ds[spec.name].attrs.get("units", "")
        expected = normalized_unit_name(spec.units)
        normalized = normalized_unit_name(actual)
        if normalized != expected:
            raise ValueError(
                f"{spec.name} units {actual!r} differ from expected {spec.units!r}; supply canonical units before training/inference"
            )
