"""Fixed physical indices and compact fields for ensemble climate-mode comparisons.

The comparison supplies time-matched ensemble residuals. No model-specific
standardization, seasonal fitting, or future EOF fitting happens here.
"""

import calendar
from pathlib import Path

import numpy as np
import xarray as xr

from workflows.analysis.enso_comparison import enso_statistics
from workflows.analysis.indices import nao_index, qbo_index, regional_mean


def coarse_field(field, mask, factor=5):
    """Area-average fixed native support; never change wet support with time.

    A coarse cell becomes missing if any supported native cell is missing.
    The returned area is the sum of native cos(latitude) weights, not merely
    the latitude of the coarse cell (coastal wet fractions matter).
    """
    field, mask = xr.align(field, mask, join="exact")
    weights = np.cos(np.deg2rad(mask.lat)) * mask.astype(float)
    area = weights.coarsen(lat=factor, lon=factor, boundary="exact").sum()
    finite = np.isfinite(field)
    missing = (mask & ~finite).coarsen(lat=factor, lon=factor, boundary="exact").max()
    summed = (
        (field.where(finite, 0) * weights)
        .coarsen(lat=factor, lon=factor, boundary="exact")
        .sum()
    )
    result = (summed / area.where(area > 0)).where(~missing)
    result.attrs.update(field.attrs)
    return result, area


def compact_physical_fields(fields, masks, enso_support, variables):
    """Retain native-grid scalar indices and only 5-degree monthly maps."""
    if "member" not in fields.dims:
        fields = fields.expand_dims(member=[0])
    values = {}
    for variable in variables:
        field = fields[variable].astype("float64")
        coarse, _ = coarse_field(field, masks[variable])
        values[variable] = coarse.astype("float32")
    sst = fields.sst.sel(lat=enso_support.lat, lon=enso_support.lon).astype(float)
    if bool((enso_support & ~np.isfinite(sst)).any()):
        raise ValueError("SST is missing on the established ENSO support")
    values["ENSO"] = regional_mean(
        sst.where(enso_support), lat_bounds=(-5, 5), lon_bounds=(190, 240)
    )
    values["NAO"] = (
        nao_index(fields[["mslp"]].astype(float), remove_monthly=False) / 100
    )
    values["QBO"] = qbo_index(fields[["u50"]].astype(float), remove_monthly=False)
    for mode, units in (("ENSO", "degC"), ("NAO", "hPa"), ("QBO", "m s-1")):
        if not np.isfinite(values[mode]).all():
            raise ValueError(f"Nonfinite {mode} index")
        values[mode].attrs["units"] = units
    result = xr.Dataset(values).transpose("member", "time", "lat", "lon", ...)
    # Normalize month labels across NetCDF, reconstruction and latent archives.
    years, months = result.time.dt.year.values, result.time.dt.month.values
    return result.assign_coords(
        time=np.array(
            [f"{y:04d}-{m:02d}-01" for y, m in zip(years, months)],
            dtype="datetime64[ns]",
        )
    )


def ensemble_residual(data, reference=None):
    """Subtract each date's ensemble mean with the existing finite-N correction.

    A deterministic reconstruction must explicitly supply its reference
    ensemble. It retains reconstruction error, including systematic errors.
    """
    ensemble = data if reference is None else reference
    n = ensemble.sizes["member"]
    if n < 2:
        raise ValueError("Need an ensemble, or an external reference ensemble")
    data, ensemble = xr.align(data, ensemble, join="exact", exclude={"member"})
    result = (
        data.astype(float) - ensemble.astype(float).mean("member", skipna=False)
    ) * np.sqrt(n / (n - 1))
    result.attrs.update(
        anomaly_definition=(
            "Reference ensemble mean removed (paired deterministic reconstruction)"
            if reference is not None
            else "Own time-matched ensemble mean removed"
        )
        + "; sqrt(N/(N-1)); no seasonal/trend fit",
        ensemble_size=n,
    )
    return result


def fit_pdo(reference_sst, area, support):
    """Fit one North Pacific EOF to training-only ensemble residual SST.

    Subtract global ocean mean SST first. Area-weighted spatial RMS of the
    loading is one, so the fixed projection retains degC amplitudes. Sign is
    positive for warm eastern relative to central North Pacific SST.
    """
    support, area = xr.align(support, area, join="exact")
    global_weights = area.where(support, 0)
    global_weights = global_weights / global_weights.sum()
    global_mean = (reference_sst.fillna(0) * global_weights).sum(("lat", "lon"))
    region = (
        support
        & (support.lat >= 20)
        & (support.lat <= 70)
        & (support.lon >= 110)
        & (support.lon <= 260)
    )
    flat = np.flatnonzero(region.values.ravel())
    if len(flat) < 20:
        raise ValueError("Insufficient North Pacific support")
    weights = area.values.ravel()[flat]
    weights = weights / weights.sum()
    fields = (reference_sst - global_mean).transpose("member", "time", "lat", "lon")
    x = fields.values.reshape(-1, region.size)[:, flat]
    if not np.isfinite(x).all():
        raise ValueError("PDO training field missing on fixed support")
    center = x.mean(0)
    x = x - center
    weighted = x * np.sqrt(weights)
    eigenvalues, vectors = np.linalg.eigh(weighted.T @ weighted)
    eof = vectors[:, -1] / np.sqrt(weights)
    lon = np.broadcast_to(region.lon.values[None], region.shape).ravel()[flat]
    east, central = lon >= 220, (lon >= 160) & (lon <= 210)
    contrast = np.average(eof[east], weights=weights[east]) - np.average(
        eof[central], weights=weights[central]
    )
    if contrast < 0:
        eof *= -1
    loading, projection, mean = [np.full(region.size, np.nan) for _ in range(3)]
    loading[flat], projection[flat], mean[flat] = eof, eof * weights, center
    basis = xr.Dataset(
        {
            name: (("lat", "lon"), value.reshape(region.shape))
            for name, value in (
                ("loading", loading),
                ("projection", projection),
                ("training_center", mean),
            )
        },
        coords=dict(lat=region.lat, lon=region.lon),
    )
    basis["global_weights"] = global_weights
    basis["support"] = region
    basis.attrs.update(
        explained_variance_fraction=float(eigenvalues[-1] / eigenvalues.sum()),
        fit_period=f"{str(reference_sst.time.values[0])[:7]} to {str(reference_sst.time.values[-1])[:7]}",
        definition="North Pacific 20-70N, 110-260E; leading area-weighted EOF of ensemble-residual SST minus global ocean mean; fixed training-only basis",
        normalization="Loading has area-weighted spatial RMS one; projected index in degC, never standardized separately for each model",
        sign="Warm eastern relative to central North Pacific positive",
    )
    return basis


def project_pdo(sst, basis):
    """Project residual SST through the SAME global-mean subtraction and EOF."""
    sst, basis = xr.align(sst, basis, join="exact")
    global_support = basis.global_weights > 0
    if bool((global_support & ~np.isfinite(sst)).any()):
        raise ValueError("PDO projection missing on fixed global support")
    global_mean = (sst.fillna(0) * basis.global_weights).sum(("lat", "lon"))
    centered = sst - global_mean - basis.training_center
    index = (centered.fillna(0) * basis.projection.fillna(0)).sum(("lat", "lon"))
    return index.rename("PDO").assign_attrs(
        units="degC", definition=basis.attrs["definition"]
    )


def mode_statistics(index, density_grid, bandwidth):
    """Reuse precisely the ENSO diagnostics, with the mode's physical units."""
    stats = enso_statistics(index, density_grid=density_grid, bandwidth_degC=bandwidth)
    units = index.attrs["units"]
    stats.attrs["pooled_std"] = stats.attrs.pop("pooled_std_degC")
    stats.attrs["kde_bandwidth"] = stats.attrs.pop("kde_bandwidth_degC")
    stats.attrs["units"] = units
    for name in ("seasonal_std", "pooled_seasonal_std", "member_std"):
        stats[name].attrs["units"] = units
    stats.psd.attrs["units"] = f"({units})^2 year"
    stats.density.attrs["units"] = f"1 / ({units})"
    stats.anomaly.attrs["units"] = units
    return stats


def plot_modes(statistics, labels, colors, path, title, units):
    """Memberwise spectrum, distribution, lag ACF and seasonal variance."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), layout="constrained")
    for source, ds in statistics.items():
        spectrum = ds.psd.isel(frequency=slice(1, None)).sortby(
            "frequency", ascending=False
        )
        curves = [
            (1 / spectrum.frequency, spectrum),
            (ds.anomaly, ds.density),
            (ds.lag_months, ds.acf),
            (ds.month, ds.seasonal_amplification),
        ]
        for ax, (x, y) in zip(axes, curves):
            ax.plot(
                x, y.mean("member"), color=colors[source], label=labels[source], lw=1.8
            )
            if y.sizes["member"] > 1:
                lo, hi = y.quantile([0.1, 0.9], "member").values
                ax.fill_between(x, lo, hi, color=colors[source], alpha=0.10)
            ax.grid(alpha=0.2)
    axes[0].set(
        xscale="log",
        yscale="log",
        xlim=(1 / 6, 20),
        xlabel="Period (years)",
        ylabel=f"PSD [({units})² year]",
    )
    axes[0].set_xticks(
        [0.25, 0.5, 1, 2, 5, 10, 20], [".25", ".5", "1", "2", "5", "10", "20"]
    )
    axes[1].set(xlabel=f"Index anomaly ({units})", ylabel="Density", ylim=(0, None))
    axes[2].axhline(0, color=".5", lw=0.7)
    axes[2].set(xlabel="Lag (months)", ylabel="ACF", xlim=(0, 120), ylim=(-0.8, 1.05))
    axes[2].set_xticks(range(0, 121, 24))
    axes[3].axhline(1, color=".5", lw=0.7)
    axes[3].set(xlabel="Month", ylabel="Monthly SD / member SD", xticks=range(1, 13))
    axes[3].set_xticklabels([calendar.month_abbr[m][0] for m in range(1, 13)])
    fig.suptitle(
        title
        + "\nEnsemble mean removed; shading: member 10–90% range (not uncertainty bounds)",
        fontsize=12,
    )
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False)
    for suffix in (".png", ".pdf"):
        fig.savefig(Path(path).with_suffix(suffix), dpi=180)
    plt.close(fig)


def map_metrics(candidate, reference, area):
    """Area-weighted pattern correlation, RMSE, and RMS amplitude ratio."""
    valid = np.isfinite(candidate) & np.isfinite(reference) & (area > 0)
    w = area.where(valid, 0)
    w = w / w.sum()
    x, y = candidate.where(valid, 0), reference.where(valid, 0)
    mx, my = float((w * x).sum()), float((w * y).sum())
    vx, vy = float((w * (x - mx) ** 2).sum()), float((w * (y - my) ** 2).sum())
    return dict(
        pattern_correlation=float((w * (x - mx) * (y - my)).sum()) / np.sqrt(vx * vy),
        rmse=float(np.sqrt((w * (x - y) ** 2).sum())),
        rms_amplitude_ratio=float(np.sqrt((w * x * x).sum() / (w * y * y).sum())),
    )


def compare_stationary_patterns_and_ae_errors(output):
    """Compare the late stationary control to historical climate, and audit AE drift.

    Late constant-CO2 output is not expected to match the forced future climate.
    A deterministic AE also retains its reconstruction errors after subtracting
    the reference ensemble mean; those errors can contaminate apparent PDO
    persistence. Keep both checks alongside the main same-period comparisons.
    """
    import pandas as pd

    output = Path(output)
    areas = xr.load_dataset(output / "areas.nc")
    rows = []
    for variable in ("sst", "t2m", "mtpr", "d20", "ohc300"):
        late = xr.load_dataset(
            output / "2071-2100/teleconnections" / f"constant_ENSO_{variable}.nc"
        )
        for baseline in ("ae", "reference"):
            early = xr.load_dataset(
                output / "1966-1995/teleconnections" / f"{baseline}_ENSO_{variable}.nc"
            )
            for lag in late.lag.values:
                for statistic in ("slope", "one_sd_pattern"):
                    metric = map_metrics(
                        late[statistic].sel(lag=lag),
                        early[statistic].sel(lag=lag),
                        areas[variable],
                    )
                    rows.append(
                        dict(
                            source="constant",
                            source_period="2071-2100",
                            baseline=baseline,
                            baseline_period="1966-1995",
                            variable=variable,
                            lag_months=int(lag),
                            statistic=statistic,
                            **metric,
                        )
                    )
    pd.DataFrame(rows).to_csv(
        output / "stationary_vs_historical_patterns.csv", index=False
    )
    fidelity = []
    for period in ("1966-1995", "2071-2100"):
        ae = xr.load_dataset(output / period / "ae_indices.nc").isel(member=0)
        reference = xr.load_dataset(output / period / "reference_indices.nc").isel(
            member=0
        )
        xr.align(ae, reference, join="exact")
        t = np.arange(ae.sizes["time"]) / 12
        for mode in ("ENSO", "PDO", "NAO", "QBO"):
            x, y = ae[mode].values, reference[mode].values
            error = x - y
            fidelity.append(
                dict(
                    period=period,
                    mode=mode,
                    units=ae[mode].attrs["units"],
                    correlation=float(np.corrcoef(x, y)[0, 1]),
                    rmse=float(np.sqrt(np.mean(error**2))),
                    error_std=float(error.std()),
                    error_mean=float(error.mean()),
                    seasonal_error_std=float(
                        (ae[mode] - reference[mode])
                        .groupby("time.month")
                        .mean("time")
                        .std("month")
                    ),
                    error_trend_per_30yr=float(np.polyfit(t, error, 1)[0] * 30),
                )
            )
    pd.DataFrame(fidelity).to_csv(output / "ae_index_fidelity.csv", index=False)
