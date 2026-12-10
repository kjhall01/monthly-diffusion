"""Thin, explicit adapter for monthly-diffusion-data final products.

No regridding, meteorological unit conversion or split selection occurs here.
Source release attributes/checksums are checked when supplied. The explicit
constant-CO2 spin-up helper never changes the prescribed source values.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
import xarray as xr
from monthly_diffusion.preprocessing import mdv1_variables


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
    if "sivol" not in fields and "sic" in fields and "sit" in fields:
        fields = fields.assign(
            sivol=xr.where(raw.sic > 1.0e-6, raw.sic * raw.sit, 0.0)
            .where(raw.sic.notnull())
            .astype("float32")
        )
        fields.sivol.attrs = dict(
            units="m",
            long_name="Sea-ice equivalent thickness",
            derivation="sic * sit; zero on wet ice-free cells; missing on land",
        )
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


def open_canonical_state(path, *, expected_attrs=None):
    """Open both complete canonical components for historical analysis/rollout scripts."""
    fields = open_state_dataset(path, expected_attrs=expected_attrs)
    if "member" in fields.dims:
        raise ValueError("Select one source member before training")
    names = {
        component: [v.name for v in mdv1_variables() if v.component == component]
        for component in ("atmosphere", "ocean")
    }
    for component in names:
        missing = set(names[component]) - set(fields.data_vars)
        if missing:
            raise ValueError(
                f"Missing canonical {component} variables: {sorted(missing)}"
            )
    return fields[names["atmosphere"]], fields[names["ocean"]], static_fields(fields)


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


def hold_first_co2_back_to(co2, start):
    """Explicit constant prefix for spin-up; original monthly values stay exact.

    This is a caller-requested spin-up assumption, not earlier observed CO2.
    The existing prescribed product is never modified on disk.
    """
    first = np.asarray(co2.time.values)[0].astype("datetime64[M]")
    start = np.datetime64(start, "M")
    if start >= first:
        raise ValueError("Constant prefix must begin before the first prescribed month")
    dates = np.arange(start, first, dtype="datetime64[M]").astype("datetime64[ns]")
    prefix = xr.DataArray(
        np.full(len(dates), float(co2.values[0]), dtype=co2.dtype),
        dims="time",
        coords=dict(time=dates),
        name="co2",
    )
    # Derived products may carry auxiliary year/month coordinates. Keep only
    # the time coordinate here, never feed inconsistent coordinates to concat.
    result = xr.concat([prefix, co2.reset_coords(drop=True)], dim="time")
    result.attrs.update(
        co2.attrs,
        spinup_prefix_start=str(start),
        spinup_prefix_end=str(dates[-1])[:7],
        spinup_prefix_ppm=float(co2.values[0]),
        spinup_prefix="constant first available CO2 value",
    )
    return result
