"""Thin, explicit adapter for monthly-diffusion-data final products.

No regridding, meteorological unit conversion or split selection occurs here.
Source release attributes/checksums are checked when supplied.
"""

from monthly_diffusion.checkpoints import read_run, load_latents, load_checkpoint
from pathlib import Path
import hashlib
import json
import numpy as np
import xarray as xr


def resolve_state_path(path):
    """Use the verified NetCDF sibling of an old Zarr path when available.

    Saved runs keep their original source identity. Conversion publishes the
    .nc file and its verification report only after checking every array.
    Explicit NetCDF paths work without a conversion report.
    """
    path = Path(path).expanduser()
    if path.suffix == ".zarr":
        netcdf = path.with_suffix(".nc")
        report_path = path.with_suffix(".conversion.json")
        if netcdf.is_file() and report_path.is_file():
            report = json.loads(report_path.read_text())
            if netcdf.stat().st_size != report["output_bytes"]:
                raise ValueError(f"Converted NetCDF size changed: {netcdf}")
            metadata = path / ".zmetadata"
            if (
                metadata.exists()
                and metadata.stat().st_mtime_ns > netcdf.stat().st_mtime_ns
            ):
                raise ValueError(
                    f"Zarr metadata changed after conversion; regenerate {netcdf}"
                )
            return netcdf
    return path


def open_netcdf_dataset(path, *, chunks=None):
    """Keep each variable's HDF5 cache small when reading many climate fields."""
    import netCDF4

    # One 12-month, 1-degree float32 field fits in 4 MiB. The default is
    # 64 MiB per variable, which adds up across an ensemble of NetCDF files.
    netCDF4.set_chunk_cache(size=4 * 1024**2, nelems=1009, preemption=1.0)
    dataset = xr.open_dataset(path, engine="netcdf4", chunks=chunks, cache=False)
    report_path = Path(path).with_suffix(".conversion.json")
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        # NetCDF collapses one-element attribute lists to scalars. Restore the
        # original provenance containers recorded by the lossless exporter.
        for name in report.get("list_attributes", []):
            dataset.attrs[name] = np.atleast_1d(dataset.attrs[name]).tolist()
    return dataset


def open_state_dataset(path, *, expected_attrs=None):
    """Open a Zarr/NetCDF Dataset; expose canonical names without requiring all variables.

    Callers select their variables, member and training/validation periods.
    """
    # Keep the caller's logical path stable across the move to an external disk.
    source_path = Path(path).expanduser().absolute()
    path = resolve_state_path(path)
    raw = (
        xr.open_zarr(path, consolidated=True)
        if path.suffix == ".zarr" or path.is_dir()
        else open_netcdf_dataset(path, chunks={})
    )
    for name, expected in (expected_attrs or {}).items():
        if raw.attrs.get(name) != expected:
            raw.close()
            raise ValueError(
                f"Source {name} does not match the requested release: {raw.attrs.get(name)!r}"
            )
    fields = raw
    if "ohc300_700" in fields and "ohc700_minus_ohc300" not in fields:
        fields = fields.rename({"ohc300_700": "ohc700_minus_ohc300"})
    fields.attrs.update(dict(raw.attrs), source_path=str(source_path))
    # xarray rename/assign drop the source's close callback. Retain it so a
    # context manager also closes the NetCDF handle behind derived fields.
    if fields is not raw:
        fields.set_close(raw.close)
    return fields


def static_fields(dataset):
    """Extract topography/land mask, checking that time-dependent storage is constant."""
    statics = dataset[["phi_s", "lsm"]]
    if "time" in statics.dims:
        for name in statics:
            if "time" in statics[name].dims and not bool(
                (statics[name] == statics[name].isel(time=0)).all().compute()
            ):
                raise ValueError(f"{name} varies with time")
        statics = statics.isel(time=0, drop=True)
    return statics.transpose("lat", "lon").load()


def open_co2(path, *, expected_sha256=None):
    path = Path(path).expanduser()
    if expected_sha256:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("CO2 file checksum does not match the requested product")
    with xr.open_dataset(path) as ds:
        if "co2" not in ds or ds.co2.dims != ("time",):
            raise ValueError("Expected an already-prepared monthly co2(time) product")
        result = ds.co2.load()
        result.attrs.update(dict(ds.attrs), source_path=str(path.absolute()))
    return result


import torch
from torch.utils.data import Dataset, TensorDataset


from monthly_diffusion.rollout import (
    month_features,
    validate_months,
    next_month as next_month,
    co2_values,
)


from monthly_diffusion.preprocessing import (
    validate_fields as validate_fields,
    normalized_unit_name as normalized_unit_name,
    validate_units as validate_units,
)


class ComponentStates(Dataset):
    """One physical component; the other component is never loaded per batch."""

    def __init__(self, fields, component, preprocessor, co2):
        if component not in ("atmosphere", "ocean"):
            raise ValueError("component must be atmosphere or ocean")
        self.fields = fields
        self.component = component
        self.preprocessor = preprocessor
        self.names = [
            v.name for v in preprocessor.variables if v.component == component
        ]
        self.month = month_features(fields.time)
        forcing = co2_values(co2, fields.time)
        self.co2 = torch.tensor(
            preprocessor.encode_co2(forcing).values,
            dtype=torch.float32,
        )[:, None]

    def __len__(self):
        return len(self.month)

    def __getitem__(self, index):
        # Load once; retain original physical targets before guarded transforms.
        physical = self.fields.isel(time=index).compute()
        normalized = self.preprocessor.encode(physical, self.component)
        state = np.stack(
            [normalized[name].transpose("lat", "lon").values for name in self.names]
        )
        if self.component == "ocean":
            physical = self.preprocessor.mask_ocean(physical)
        target = np.stack(
            [
                physical[name]
                # Physical metrics include restored constants, even if a cell
                # that was constant in training changes during validation.
                .where(
                    self.preprocessor.stats[name].get(
                        "data_mask", self.preprocessor.stats[name]["mask"]
                    )
                )
                .transpose("lat", "lon")
                .values
                for name in self.names
            ]
        ).astype("float32")
        return (
            torch.from_numpy(state),
            torch.from_numpy(target),
            self.month[index],
            self.co2[index],
        )

    def materialize(self, *, check_interruption=None):
        """Prepare this split once, using exactly the existing monthly arithmetic.

        CPU tensors retain NaNs, raw physical targets and variable order. No
        randomness is consumed, so DataLoader shuffles and VAE posterior draws
        are unchanged. The returned dataset does not retain the xarray fields.
        The optional callback lets a training driver check its walltime budget.
        """
        if not len(self):
            raise ValueError("Cannot materialize an empty component split")
        for index in range(len(self)):
            if check_interruption is not None:
                check_interruption()
            state, physical, _, _ = self[index]
            if index == 0:
                states = torch.empty(
                    (len(self), *state.shape), dtype=state.dtype, device="cpu"
                )
                targets = torch.empty(
                    (len(self), *physical.shape), dtype=physical.dtype, device="cpu"
                )
            states[index].copy_(state)
            targets[index].copy_(physical)
        return TensorDataset(states, targets, self.month, self.co2)


class LatentSequences(Dataset):
    """Chronological windows, with two initial states and H future targets."""

    def __init__(self, atmosphere, ocean, time, steps=3, *, co2=None):
        validate_months(time)
        if steps < 1 or len(time) < steps + 2:
            raise ValueError("Not enough adjacent states for the rollout horizon")
        self.atmosphere, self.ocean = atmosphere, ocean
        self.month, self.steps = month_features(time), steps
        self.co2 = (
            None
            if co2 is None
            else torch.as_tensor(np.asarray(co2), dtype=torch.float32)
        )
        if self.co2 is not None and self.co2.shape != (len(time),):
            raise ValueError("Supply one aligned CO2 ppm value per latent month")

    def __len__(self):
        return len(self.month) - self.steps - 1

    def __getitem__(self, i):
        s = slice(i, i + self.steps + 2)
        values = self.atmosphere[s], self.ocean[s], self.month[s]
        return values if self.co2 is None else (*values, self.co2[s])


def load_run_co2(directory):
    source = read_run(directory)["source"]
    return open_co2(source["co2_netcdf"], expected_sha256=source.get("co2_sha256"))


def load_training_latents(directory):
    """Return two training arrays, two validation arrays and their shared dates."""
    atmosphere = load_latents(directory, "atmosphere")
    ocean = load_latents(directory, "ocean")
    for split in ("training", "validation"):
        if not np.array_equal(atmosphere[split + "_time"], ocean[split + "_time"]):
            raise ValueError("Atmosphere/ocean latent dates differ")
        if atmosphere[split].shape[1] != ocean[split].shape[1]:
            raise ValueError("Coupled diffusion requires the same latent mesh")
    a = load_checkpoint(Path(directory) / "atmosphere/model.pt")["parameters"]
    o = load_checkpoint(Path(directory) / "ocean/model.pt")["parameters"]
    if (a["mesh_levels"][-1], tuple(a["rotation"])) != (
        o["mesh_levels"][-1],
        tuple(o["rotation"]),
    ):
        raise ValueError("Both AE caches must use the same latent mesh coordinates")
    return (
        atmosphere["training"],
        ocean["training"],
        atmosphere["validation"],
        ocean["validation"],
        atmosphere["training_time"],
        atmosphere["validation_time"],
    )


def select_period(fields, period):
    """Select a complete monthly interval; reject truncated source coverage."""
    selected = fields.sel(time=period)
    validate_months(selected.time)
    endpoints = [
        f"{int(selected.time.dt.year[i]):04d}-{int(selected.time.dt.month[i]):02d}"
        for i in (0, -1)
    ]
    if endpoints != [period.start, period.stop]:
        raise ValueError(
            f"Data does not cover the requested period {period.start} through {period.stop}"
        )
    return selected
