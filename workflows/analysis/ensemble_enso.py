"""ENSO anomalies from time-matched ensembles, plus small reusable SST caches.

Subtract each simulation's own ensemble mean. A single AE reconstruction can
instead use an explicitly supplied reference ensemble for a paired comparison;
it must never subtract its own single-member mean. No trend or seasonal fit.
"""

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from workflows.analysis.archives import ClimateArchive
from workflows.analysis.enso_dynamics import BOXES, box_ec
from workflows.analysis.indices import regional_mean
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.trajectory import complete_period
from workflows.data.dataloader import normalized_unit_name


def regional_ensemble_anomalies(raw, *, ensemble=None):
    """Return residuals and the removed mean, retaining physical degree-C units.

    sqrt(N/(N-1)) matches internal_variability's finite-ensemble correction.
    It adjusts amplitude, not ACF. With an external reference ensemble, the
    same correction is applied to both the reference member and its AE output.
    The latter retains reconstruction errors and is labelled as a paired test.
    """
    external = ensemble is not None
    ensemble = raw if ensemble is None else ensemble
    for data in (raw, ensemble):
        if "member" not in data.dims:
            raise ValueError("Supply an explicit ensemble member dimension")
        if len(np.unique(data.member)) != data.sizes["member"]:
            raise ValueError("Duplicate ensemble members")
        dates = pd.DatetimeIndex(data.time.values)
        if len(dates) < 2 or np.any(np.diff(dates.year * 12 + dates.month) != 1):
            raise ValueError("Need consecutive monthly ensemble indices")
        for name in BOXES:
            if data[name].dims not in (("member", "time"), ("time", "member")):
                raise ValueError(f"Expected [member, time] for {name}")
            if not np.isfinite(data[name]).all():
                raise ValueError(f"Nonfinite ensemble index: {name}")
    n = ensemble.sizes["member"]
    if n < 2:
        raise ValueError("Ensemble-mean removal needs at least two ensemble members")
    raw, ensemble = xr.align(
        raw[list(BOXES)], ensemble[list(BOXES)], join="exact", exclude={"member"}
    )
    mean = ensemble.mean("member", skipna=False)
    scale = float(np.sqrt(n / (n - 1)))
    residual = ((raw - mean) * scale).transpose("member", "time")
    e, c = box_ec(residual.nino4, residual.nino12)
    residual = residual.assign(E=e, C=c)
    description = (
        "time-matched reference ensemble mean removed; paired reconstruction diagnostic"
        if external
        else "time-matched own ensemble mean removed"
    )
    residual.attrs.update(
        anomaly_definition=description + "; sqrt(N/(N-1)); no seasonal or trend fit",
        ensemble_members=n,
        amplitude_correction=scale,
    )
    mean.attrs.update(
        ensemble_members=n, description=description, amplitude_correction=scale
    )
    for data in (residual, mean):
        for name in data:
            data[name].attrs["units"] = "degC"
    return residual, mean


def ensemble_field_anomalies(field, *, ensemble=None):
    """Lazy physical-field residuals using the exact same-month ensemble mean.

    A single-member AE may explicitly supply the reference ensemble. Missing
    members at a cell leave that cell missing; do not vary N in space or time.
    No seasonal or trend fit is made. The finite-N correction matches the index.
    """
    if "member" not in field.dims:
        field = field.expand_dims(member=[0])
    ensemble = field if ensemble is None else ensemble
    if "member" not in ensemble.dims or ensemble.sizes["member"] < 2:
        raise ValueError("Ensemble-mean removal requires at least two members")
    for data in (field, ensemble):
        if len(np.unique(data.member.values)) != data.sizes["member"]:
            raise ValueError("Duplicate ensemble members")
        dates = pd.DatetimeIndex(data.time.values).to_period("M").asi8
        if not len(dates) or np.any(np.diff(dates) != 1):
            raise ValueError("Need consecutive monthly fields")
    field, ensemble = xr.align(field, ensemble, join="exact", exclude={"member"})
    count = ensemble.sizes["member"]
    result = (
        field.astype("float64")
        - ensemble.astype("float64").mean("member", skipna=False)
    ) * np.sqrt(count / (count - 1))
    result.attrs.update(field.attrs)
    result.attrs["anomaly_definition"] = (
        "Exact time-matched ensemble mean removed; sqrt(N/(N-1)); no seasonal/trend fit"
    )
    return result


def reference_ensemble_boxes(paths, support, years, cache):
    """Read only SST boxes from explicit member files; reuse a validated cache.

    All members use the same fixed ocean support as the AE/rollout diagnostics.
    Read at most five years of the tropical region at once, never full fields.
    """
    paths, cache = [Path(p).resolve() for p in paths], Path(cache)
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("Supply at least two distinct reference member files")
    identity = dict(
        files=[
            dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
            for p in paths
        ],
        years=list(years),
        support_sha256=hashlib.sha256(
            np.asarray(support, dtype=np.uint8).tobytes()
        ).hexdigest(),
        lat=support.lat.values.tolist(),
        lon=support.lon.values.tolist(),
    )
    guard_cache(cache.with_suffix(".json"), identity)
    if cache.exists():
        return xr.load_dataset(cache)
    archive = ClimateArchive(paths)
    try:
        if normalized_unit_name(archive.units["sst"]) != normalized_unit_name("degC"):
            raise ValueError("Reference SST must be in Celsius")
        dates = complete_period(archive.time, years)
        ilat = np.flatnonzero(np.isin(archive.lat, support.lat))
        ilon = np.flatnonzero(np.isin(archive.lon, support.lon))
        if not np.array_equal(archive.lat[ilat], support.lat) or not np.array_equal(
            archive.lon[ilon], support.lon
        ):
            raise ValueError("Reference and diagnostic support grids differ")
        positions = np.flatnonzero(np.isin(archive.time.values, dates.values))
        pieces = []
        for block in archive.blocks(positions, 60):
            field = archive.read(
                "sst",
                block,
                lat=slice(ilat[0], ilat[-1] + 1),
                lon=slice(ilon[0], ilon[-1] + 1),
            )
            if bool((support & ~np.isfinite(field)).any()):
                raise ValueError(
                    "Reference ensemble has missing SST on fixed diagnostic support"
                )
            field = field.where(support)
            pieces.append(
                xr.Dataset(
                    {
                        name: regional_mean(field, lat_bounds=a, lon_bounds=b)
                        for name, (a, b) in BOXES.items()
                    }
                )
            )
            logging.info(
                "Reference ensemble SST boxes through %s",
                str(field.time.values[-1])[:7],
            )
        raw = xr.concat(pieces, "time")
        raw.attrs["description"] = (
            "Raw SST boxes on common fixed support; one coordinate per E3SM member"
        )
        save_dataset(raw, cache)
        return raw
    finally:
        archive.close()


def restore_raw_boxes(indices, fitted):
    """Invert an existing saved monthly-intercept/linear-trend fit exactly.

    This lets updated diagnostics reuse tiny caches instead of reading physical
    rollout archives. These are raw SST indices again, not detrended inputs.
    """
    dates = pd.DatetimeIndex(indices.time.values)
    origin = pd.Timestamp(fitted.attrs["time_origin"])
    years = xr.DataArray(
        (dates.year * 12 + dates.month - (origin.year * 12 + origin.month)) / 12,
        dims="time",
        coords={"time": indices.time},
    )
    raw = {}
    for name in BOXES:
        cycle = (
            fitted[name + "_monthly_intercept"]
            .sel(month=indices.time.dt.month)
            .drop_vars("month")
        )
        raw[name] = indices[name] + cycle + fitted[name + "_trend"] * years
    return xr.Dataset(raw).transpose("member", "time")


def compare_ensemble_enso(
    raw_boxes,
    output,
    periods,
    labels,
    colors,
    *,
    reference_ensemble=None,
    external_mean_sources=(),
    segment_months=240,
    max_lag=120,
    bandwidth_degC=0.2,
    make_plots=True,
):
    """Save per-member ENSO diagnostics after exact ensemble-mean subtraction.

    external_mean_sources explicitly identifies single-member reference/AE
    curves using the supplied E3SM ensemble. Every other source uses its own
    ensemble; one-member rollouts are rejected rather than silently detrended.
    """
    from workflows.analysis.enso_comparison import enso_statistics, plot_enso_comparison

    output = Path(output)
    identity = dict(
        method="time-matched ensemble mean; sqrt(N/(N-1)); no seasonal/trend fit",
        periods=[list(p) for p in periods],
        external_mean_sources=list(external_mean_sources),
        segment_months=segment_months,
        max_lag=max_lag,
        bandwidth_degC=bandwidth_degC,
        input_sha256={},
    )
    for name, raw in {
        **raw_boxes,
        **(
            {"mean_reference": reference_ensemble}
            if reference_ensemble is not None
            else {}
        ),
    }.items():
        digest = hashlib.sha256()
        digest.update(np.asarray(raw.time, dtype="datetime64[ns]").tobytes())
        digest.update(str(raw.member.values.tolist()).encode())
        for box in BOXES:
            digest.update(
                np.asarray(
                    raw[box].transpose("member", "time"), dtype=np.float64
                ).tobytes()
            )
        identity["input_sha256"][name] = digest.hexdigest()
    guard_cache(output / "identity.json", identity)
    rows, skipped = [], []
    for years in periods:
        period = f"{years[0]}-{years[1]}"
        anomalies, means = {}, {}
        for name, raw in raw_boxes.items():
            # Some completed experiments end in 2006. Never substitute a
            # different interval or silently analyze an incomplete period.
            available = pd.DatetimeIndex(raw.time.values)
            expected = pd.date_range(f"{years[0]}-01", f"{years[1]}-12", freq="MS")
            if not expected.isin(available).all():
                skipped.append(
                    dict(
                        period=period, source=name, reason="period not fully available"
                    )
                )
                continue
            ensemble = None
            if name in external_mean_sources:
                if reference_ensemble is None:
                    raise ValueError(
                        f"{name}: supply the reference ensemble explicitly"
                    )
                ensemble = complete_period(reference_ensemble, years)
            anomalies[name], means[name] = regional_ensemble_anomalies(
                complete_period(raw, years), ensemble=ensemble
            )
        bound = (
            max(float(abs(a.nino34).max()) for a in anomalies.values())
            + 3 * bandwidth_degC
        )
        products = {}
        for name, residual in anomalies.items():
            destination = output / "enso" / period
            save_dataset(residual, destination / f"{name}_indices.nc")
            save_dataset(means[name], destination / f"{name}_removed_ensemble_mean.nc")
            index = residual.nino34.assign_attrs(residual.attrs)
            product = enso_statistics(
                index,
                density_grid=np.linspace(-bound, bound, 601),
                bandwidth_degC=bandwidth_degC,
                segment_months=segment_months,
                max_lag=max_lag,
            )
            product.attrs.update(residual.attrs)
            save_dataset(product, destination / f"{name}_statistics.nc")
            products[name] = product
            for member in product.member.values:
                rows.append(
                    dict(
                        period=period,
                        source=name,
                        member=str(member),
                        nino34_std_degC=float(product.member_std.sel(member=member)),
                        acf_12_months=float(
                            product.acf.sel(member=member, lag_months=12)
                        ),
                        acf_24_months=float(
                            product.acf.sel(member=member, lag_months=24)
                        ),
                        ensemble_members=residual.attrs["ensemble_members"],
                        amplitude_correction=residual.attrs["amplitude_correction"],
                        anomaly_definition=residual.attrs["anomaly_definition"],
                    )
                )
        if make_plots:
            plot_enso_comparison(
                products,
                dict(
                    sources={
                        name: dict(label=labels[name], color=colors[name])
                        for name in products
                    },
                    segment_months=segment_months,
                    max_lag_months=max_lag,
                    dpi=180,
                    legend_columns=2,
                    anomaly_label="Time-matched ensemble mean removed; no seasonal or trend fit",
                    figsize=(17.6, 6.2),
                    top=0.82,
                    bottom=0.34,
                    legend_y=0.015,
                ),
                output / "enso" / period / "enso_comparison",
                years,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "enso_metrics.csv", index=False)
    summary = frame.groupby(["period", "source"])[
        ["nino34_std_degC", "acf_12_months", "acf_24_months"]
    ].agg(["mean", "min", "max"])
    summary.columns = [f"{name}_{statistic}" for name, statistic in summary.columns]
    summary.reset_index().to_csv(output / "summary.csv", index=False)
    pd.DataFrame(skipped, columns=["period", "source", "reason"]).to_csv(
        output / "unavailable_periods.csv", index=False
    )
    return frame
