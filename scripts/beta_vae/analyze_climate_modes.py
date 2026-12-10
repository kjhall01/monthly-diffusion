"""Compare physical ENSO/PDO/NAO/QBO and lagged teleconnections.

Run cache_climate_modes.py first. All modes retain physical amplitudes and use
time-matched ensemble-mean removal. The deterministic AE uses the E3SM ensemble
mean. Fit one PDO EOF on reference 1966-2006, then freeze its projection.
"""

import sys
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import file_digest
from workflows.analysis.climate_modes import (
    ensemble_residual,
    fit_pdo,
    project_pdo,
    mode_statistics,
    plot_modes,
    map_metrics,
    compare_stationary_patterns_and_ae_errors,
)
from workflows.analysis.lim_comparison import (
    lagged_enso_maps,
    plot_teleconnection_panels,
)
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.model_comparison import guard_cache

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
OUTPUT = RUN / "analysis/climate_modes"
PERIODS = [(1966, 1995), (2071, 2100)]
LAGS = [-12, -6, 0, 6, 12]
LABELS = {
    "reference": "E3SM (5 members)",
    "ae": "VAE posterior-mean AE",
    "diffusion": "Rising CO₂ DiT (3)",
    "constant": "348 ppm DiT (3)",
}
COLORS = dict(
    reference="#222222", ae="#168a62", diffusion="#c65322", constant="#356bc2"
)
MODE_UNITS = dict(ENSO="°C", PDO="°C", NAO="hPa", QBO="m/s")
FIELDS = {
    "ENSO": ["sst", "t2m", "mtpr", "d20", "ohc300"],
    "PDO": ["sst"],
    "NAO": ["mslp"],
    "QBO": ["u50"],
}
CONVERSIONS = dict(
    sst=(1, "°C"),
    t2m=(1, "K"),
    mtpr=(86400, "mm/day"),
    d20=(1, "m"),
    ohc300=(1e-9, "GJ/m²"),
    mslp=(0.01, "hPa"),
    u50=(1, "m/s"),
)
logging.basicConfig(level=logging.WARNING)
logging.getLogger("fontTools").setLevel(logging.WARNING)

cache_identity = file_digest(OUTPUT / "cache_identity.json")
guard_cache(
    OUTPUT / "analysis_identity.json",
    dict(
        version=1,
        cache_identity=cache_identity,
        periods=PERIODS,
        lags=LAGS,
        pdo_fit=[1966, 2006],
        pdo_global_mean_removed=True,
        anomaly="time-matched ensemble mean removed; sqrt(N/(N-1)); deterministic AE uses reference ensemble",
        lag="positive lag means field follows index",
        pdo_support="Common complete SST support across evaluated sources and dates; EOF values fit only on reference training years",
        nao="Native-grid area-weighted Azores 35-45N,330-360E minus Iceland 60-70N,330-350E; Pa to hPa; no separate temporal standardization",
        qbo="Native-grid area-weighted zonal wind at 50 hPa,5S-5N; single-level proxy",
    ),
)
identity = file_digest(OUTPUT / "analysis_identity.json")
raw = {}
years = json.loads((OUTPUT / "cache_identity.json").read_text())["years"]
for source in LABELS:
    annual = []
    for year in years:
        with xr.open_dataset(
            OUTPUT / "monthly_cache" / source / f"{year}.nc"
        ) as handle:
            if handle.attrs.get("identity_sha256") != cache_identity:
                raise ValueError(f"Changed cache for {source}/{year}")
            annual.append(handle.load())
    raw[source] = xr.concat(annual, dim="time", join="exact", combine_attrs="drop")
    print(f"Loaded {source}", flush=True)
areas = xr.load_dataset(OUTPUT / "areas.nc")
support = xr.concat(
    [np.isfinite(ds.sst).all(("member", "time")) for ds in raw.values()], dim="source"
).all("source") & (areas.sst > 0)
training = raw["reference"].sst.sel(time=slice("1966", "2006"))
basis = fit_pdo(ensemble_residual(training), areas.sst, support)
basis.attrs["identity_sha256"] = identity
save_dataset(basis, OUTPUT / "pdo_reference_basis.nc")
print(
    f"PDO leading EOF: {basis.attrs['explained_variance_fraction']:.1%} of training North Pacific residual variance",
    flush=True,
)
plot_teleconnection_panels(
    ["PDO fixed reference loading"],
    ["Training 1966–2006"],
    [[basis.loading]],
    ["unit spatial RMS"],
    OUTPUT / "pdo_loading",
    "One reference-derived basis used for all sources and both periods",
)

indices, residuals = {}, {}
for first, last in PERIODS:
    period = f"{first}-{last}"
    destination = OUTPUT / period
    destination.mkdir(parents=True, exist_ok=True)
    selected = {
        name: ds.sel(time=slice(str(first), str(last))) for name, ds in raw.items()
    }
    for source, ds in selected.items():
        anomaly = ensemble_residual(
            ds, selected["reference"] if source == "ae" else None
        )
        index = anomaly[["ENSO", "NAO", "QBO"]].copy()
        index["PDO"] = project_pdo(anomaly.sst, basis)
        index.attrs.update(anomaly.attrs, identity_sha256=identity)
        for mode, units in MODE_UNITS.items():
            index[mode].attrs.update(
                units=units, anomaly_definition=anomaly.attrs["anomaly_definition"]
            )
        indices[period, source] = index
        residuals[period, source] = anomaly
        save_dataset(index, destination / f"{source}_indices.nc")
del raw, selected, annual, training

summary, members = [], []
for first, last in PERIODS:
    period = f"{first}-{last}"
    destination = OUTPUT / period
    for mode, units in MODE_UNITS.items():
        # Same absolute KDE bandwidth for every source; reference-only choice.
        ref = indices[period, "reference"][mode]
        bandwidth = 0.15 * float(ref.std("time").mean())
        all_values = np.concatenate(
            [indices[period, source][mode].values.ravel() for source in LABELS]
        )
        lo, hi = np.percentile(all_values, [0.05, 99.95])
        density_grid = np.linspace(lo - 3 * bandwidth, hi + 3 * bandwidth, 400)
        statistics = {}
        for source in LABELS:
            index = indices[period, source][mode]
            stats = mode_statistics(index, density_grid, bandwidth)
            stats.attrs["identity_sha256"] = identity
            statistics[source] = stats
            save_dataset(stats, destination / f"{source}_{mode}_statistics.nc")
            spec = stats.psd
            band = (spec.frequency >= 1 / 7) & (spec.frequency <= 1 / 2)
            df = float(spec.frequency[1] - spec.frequency[0])
            for member in stats.member.values:
                one = stats.sel(member=member)
                power = one.psd.where(band, drop=True)
                members.append(
                    dict(
                        period=period,
                        mode=mode,
                        source=source,
                        member=int(member),
                        units=units,
                        std=float(one.member_std),
                        **{
                            f"acf_{lag}": float(one.acf.sel(lag_months=lag))
                            for lag in (1, 6, 12, 24, 36, 60)
                        },
                        power_2_7_year=float(power.sum()) * df,
                        power_under_6_month=float(
                            one.psd.where(spec.frequency > 2, 0).sum()
                        )
                        * df,
                        peak_period_2_7_year=1
                        / float(
                            power.frequency.isel(frequency=power.argmax("frequency"))
                        ),
                        seasonal_peak_month=int(one.seasonal_std.idxmax("month")),
                    )
                )
            summary.append(
                dict(
                    period=period,
                    mode=mode,
                    source=source,
                    units=units,
                    std=float(stats.member_std.mean()),
                    std_min=float(stats.member_std.min()),
                    std_max=float(stats.member_std.max()),
                    **{
                        f"acf_{lag}": float(
                            stats.acf.sel(lag_months=lag).mean("member")
                        )
                        for lag in (1, 6, 12, 24, 36, 60)
                    },
                    power_2_7_year=float(
                        stats.psd.where(band, 0).sum("frequency").mean("member")
                    )
                    * df,
                )
            )
        plot_modes(
            statistics,
            LABELS,
            COLORS,
            destination / f"{mode}_diagnostics",
            f"{mode} | {period}",
            units,
        )
        print(f"Finished {period} {mode} diagnostics", flush=True)
pd.DataFrame(summary).to_csv(OUTPUT / "index_summary.csv", index=False)
pd.DataFrame(members).to_csv(OUTPUT / "member_metrics.csv", index=False)

# Identical lag alignment for every mode. Slopes retain physical units, while
# one-SD maps also expose loss of event amplitude hidden by per-unit regression.
metrics, products = [], {}
for first, last in PERIODS:
    period = f"{first}-{last}"
    destination = OUTPUT / period / "teleconnections"
    destination.mkdir(parents=True, exist_ok=True)
    for mode, variables in FIELDS.items():
        for variable in variables:
            factor, units = CONVERSIONS[variable]
            maps = {}
            for source in LABELS:
                path = destination / f"{source}_{mode}_{variable}.nc"
                field = residuals[period, source][variable] * factor
                field.attrs["units"] = units
                index = indices[period, source][mode]
                if path.exists():
                    result = xr.load_dataset(path)
                    if result.attrs.get("identity_sha256") != identity:
                        raise ValueError(f"Changed map cache: {path}")
                else:
                    result = lagged_enso_maps(
                        field, index, LAGS, remove_seasonal_trend=False
                    )
                    result.attrs.update(
                        identity_sha256=identity,
                        mode=mode,
                        lag_definition=f"Positive lag: {variable} at t+lag regressed on its own {mode} at t",
                        anomaly_definition=indices[period, source].attrs[
                            "anomaly_definition"
                        ],
                    )
                    result.slope.attrs["units"] = (
                        f"{units} per {MODE_UNITS[mode]} {mode}"
                    )
                    result["one_sd_pattern"] = result.slope * index.std("time").mean(
                        "member"
                    )
                    result.one_sd_pattern.attrs["units"] = units
                    save_dataset(result, path)
                maps[source] = result
            common = xr.concat(
                [m.complete_support for m in maps.values()], dim="source"
            ).all("source")
            save_dataset(
                common.rename("support").to_dataset(),
                destination / f"{mode}_{variable}_support.nc",
            )
            maps = {source: product.where(common) for source, product in maps.items()}
            products[period, mode, variable] = maps
            for source in ("ae", "diffusion", "constant"):
                for baseline in ("ae", "reference"):
                    if source == baseline:
                        continue
                    for lag in LAGS:
                        for statistic in ("slope", "one_sd_pattern"):
                            values = map_metrics(
                                maps[source][statistic].sel(lag=lag),
                                maps[baseline][statistic].sel(lag=lag),
                                areas[variable],
                            )
                            metrics.append(
                                dict(
                                    period=period,
                                    mode=mode,
                                    variable=variable,
                                    source=source,
                                    baseline=baseline,
                                    lag_months=lag,
                                    statistic=statistic,
                                    **values,
                                )
                            )
            plot_teleconnection_panels(
                [f"Lag {lag:+d} months" for lag in LAGS],
                list(LABELS.values()),
                [
                    [maps[source].slope.sel(lag=lag) for source in LABELS]
                    for lag in LAGS
                ],
                [f"{units} / {MODE_UNITS[mode]} {mode}"] * len(LAGS),
                destination / f"{mode}_{variable}_lags",
                f"{mode} → {variable} | {period} | positive lag: field follows index\nEnsemble residuals; fixed common support; area-averaged 5° fields",
                shared_scale=True,
            )
            print(f"Finished {period} {mode} → {variable} lag maps", flush=True)
    plot_teleconnection_panels(
        FIELDS["ENSO"],
        list(LABELS.values()),
        [
            [
                products[period, "ENSO", variable][source].one_sd_pattern.sel(lag=0)
                for source in LABELS
            ]
            for variable in FIELDS["ENSO"]
        ],
        [CONVERSIONS[v][1] + " per typical (+1 SD) event" for v in FIELDS["ENSO"]],
        destination / "ENSO_typical_event",
        f"ENSO typical-event amplitude | {period} | zero lag\nRegression per °C × source's mean member Niño3.4 SD",
    )
pd.DataFrame(metrics).to_csv(OUTPUT / "teleconnection_metrics.csv", index=False)
compare_stationary_patterns_and_ae_errors(OUTPUT)

fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), layout="constrained")
table = pd.DataFrame(summary)
for ax, (mode, units) in zip(axes, MODE_UNITS.items()):
    for j, source in enumerate(LABELS):
        rows = table[(table["mode"] == mode) & (table.source == source)]
        x = np.arange(2) + (j - 1.5) * 0.18
        ax.bar(x, rows["std"], width=0.17, color=COLORS[source], label=LABELS[source])
        ax.errorbar(
            x,
            rows["std"],
            yerr=[rows["std"] - rows.std_min, rows.std_max - rows["std"]],
            color=".25",
            fmt="none",
            capsize=2,
            lw=0.8,
        )
    ax.set(
        title=mode,
        ylabel=f"Member SD ({units})",
        xticks=[0, 1],
        xticklabels=["1966–1995", "2071–2100"],
    )
    ax.grid(axis="y", alpha=0.2)
fig.suptitle("Physical mode amplitudes | bars: mean member SD; whiskers: member range")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=4,
    frameon=False,
)
for suffix in ("png", "pdf"):
    fig.savefig(OUTPUT / f"mode_amplitudes.{suffix}", dpi=190)
plt.close(fig)
print(
    table[["period", "mode", "source", "std", "acf_12", "acf_24"]].to_string(
        index=False
    ),
    flush=True,
)
print(f"Saved diagnostics: {OUTPUT}", flush=True)
