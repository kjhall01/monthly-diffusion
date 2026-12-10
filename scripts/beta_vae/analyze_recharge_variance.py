"""Recharge/discharge, wind/thermocline relationships, and spatial band variance.

Use existing forecasts and physical-field caches. Periods, definitions and plot
choices are explicit below. No training, new forecasts, or model-specific scaling.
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
from workflows.analysis.climate_modes import ensemble_residual
from workflows.analysis.recharge_variance import (
    BANDS,
    BAND_LABELS,
    fixed_area_mean,
    band_variance,
    lag_relationship,
    phase_flow,
    plot_phase_planes,
    plot_lag_relationships,
    plot_variance_ratios,
    save_figure,
)
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.lim_comparison import plot_teleconnection_panels

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
PREVIOUS = RUN / "analysis/climate_modes"
OUTPUT = RUN / "analysis/recharge_variance"
PERIODS = [(1966, 1995), (2071, 2100)]
LABELS = {
    "reference": "E3SM (5)",
    "ae": "VAE posterior-mean AE",
    "diffusion": "Rising CO₂ DiT (3)",
    "constant": "348 ppm DiT (3)",
}
COLORS = dict(
    reference="#222222", ae="#168a62", diffusion="#c65322", constant="#356bc2"
)
VARIABLES = ["ohc300", "d20", "tau_x", "sst", "t2m", "mtpr", "mslp", "u50"]
PLOT_VARIABLES = ["sst", "t2m", "mtpr", "mslp", "ohc300", "u50"]
CONVERSIONS = dict(
    sst=(1, "°C"),
    t2m=(1, "K"),
    mtpr=(86400, "mm/day"),
    mslp=(0.01, "hPa"),
    ohc300=(1e-9, "GJ/m²"),
    d20=(1, "m"),
    tau_x=(1, "N/m²"),
    u50=(1, "m/s"),
)
REGIONS = {
    "global": ((-90, 90), (0, 360)),
    "tropical_pacific": ((-20, 20), (120, 280)),
    "equatorial_pacific": ((-5, 5), (120, 280)),
    "nino34": ((-5, 5), (190, 240)),
    "equatorial_global": ((-5, 5), (0, 360)),
}
PAIRS = {
    "heat_to_sst": ("ohc300", "nino34", "Basin OHC300 → Niño3.4"),
    "depth_to_sst": ("d20", "nino34", "Basin D20 → Niño3.4"),
    "sst_to_wind": ("nino34", "wind", "Niño3.4 → central-Pacific stress"),
    "wind_to_tilt": ("wind", "tilt", "Central-Pacific stress → D20 east–west tilt"),
    "tilt_to_sst": ("tilt", "nino34", "D20 east–west tilt → Niño3.4"),
}
logging.basicConfig(level=logging.WARNING)
logging.getLogger("fontTools").setLevel(logging.WARNING)
OUTPUT.mkdir(parents=True, exist_ok=True)
old_identity = file_digest(PREVIOUS / "cache_identity.json")
wind_identity = file_digest(OUTPUT / "wind_identity.json")
guard_cache(
    OUTPUT / "analysis_identity.json",
    dict(
        version=1,
        field_cache=old_identity,
        wind_cache=wind_identity,
        periods=PERIODS,
        bands=BANDS,
        welch_segment_months=240,
        overlap_months=120,
        anomaly="Own ensemble mean and sqrt(N/(N-1)); deterministic AE uses reference ensemble; no monthly-climatology or linear-trend subtraction",
        support="Common complete 5-degree cells across all sources AND both periods; areas retain native wet fractions",
        recharge="5S-5N,120E-80W mean OHC300 and mean D20 proxies; not a full ocean heat budget",
        wind="5S-5N,160E-150W mean eastward surface stress",
        tilt="Eastern D20 (210-270E) minus western D20 (150-180E), both 5S-5N",
        phase="Per-member period mean removed for geometry; scale by historical reference mean member SD only; 3x monthly arrows, >=8 samples/bin",
        map_variables=PLOT_VARIABLES,
        regions=REGIONS,
    ),
)
identity = file_digest(OUTPUT / "analysis_identity.json")
areas = xr.merge(
    [xr.load_dataset(PREVIOUS / "areas.nc"), xr.load_dataset(OUTPUT / "wind_area.nc")]
)
indices = {}
for first, last in PERIODS:
    period = f"{first}-{last}"
    for source in LABELS:
        index = xr.load_dataset(PREVIOUS / period / f"{source}_indices.nc")
        indices[period, source] = index[["ENSO"]].rename(ENSO="nino34")
products, summary, supports = {}, [], {}

# Work through one physical variable at a time; full native fields are never
# materialized here. Complete support is common to both evaluation periods.
for variable in VARIABLES:
    raw = {}
    for first, last in PERIODS:
        period = f"{first}-{last}"
        for source in LABELS:
            pieces = []
            for year in range(first, last + 1):
                path = (
                    (
                        OUTPUT / "wind_cache"
                        if variable == "tau_x"
                        else PREVIOUS / "monthly_cache"
                    )
                    / source
                    / f"{year}.nc"
                )
                with xr.open_dataset(path) as handle:
                    expected = wind_identity if variable == "tau_x" else old_identity
                    if handle.attrs.get("identity_sha256") != expected:
                        raise ValueError(f"Stale physical field: {path}")
                    pieces.append(handle[variable].load())
            raw[period, source] = xr.concat(pieces, dim="time", join="exact")
    support = xr.concat(
        [np.isfinite(f).all(("member", "time")) for f in raw.values()],
        dim="source_period",
    ).all("source_period") & (areas[variable] > 0)
    supports[variable] = support
    factor, units = CONVERSIONS[variable]
    for first, last in PERIODS:
        period = f"{first}-{last}"
        for source in LABELS:
            anomaly = (
                ensemble_residual(
                    raw[period, source],
                    raw[period, "reference"] if source == "ae" else None,
                )
                * factor
            )
            anomaly.attrs["units"] = units
            if variable in ("ohc300", "d20"):
                indices[period, source][variable] = fixed_area_mean(
                    anomaly, areas[variable], support, (-5, 5), (120, 280)
                )
                indices[period, source][variable].attrs["units"] = units
                if variable == "d20":
                    east = fixed_area_mean(
                        anomaly, areas.d20, support, (-5, 5), (210, 270)
                    )
                    west = fixed_area_mean(
                        anomaly, areas.d20, support, (-5, 5), (150, 180)
                    )
                    indices[period, source]["tilt"] = east - west
                    indices[period, source].tilt.attrs["units"] = "m"
            elif variable == "tau_x":
                indices[period, source]["wind"] = fixed_area_mean(
                    anomaly, areas.tau_x, support, (-5, 5), (160, 210)
                )
                indices[period, source].wind.attrs["units"] = units
            path = OUTPUT / period / "variance" / f"{source}_{variable}.nc"
            if path.exists():
                result = xr.load_dataset(path)
                if result.attrs.get("identity_sha256") != identity:
                    raise ValueError(f"Stale variance result {path}")
            else:
                result = band_variance(anomaly, support)
                result.attrs.update(identity_sha256=identity, physical_units=units)
                save_dataset(result, path)
            products[period, source, variable] = result
            for region, (lat, lon) in REGIONS.items():
                mean_power = fixed_area_mean(
                    result.variance, areas[variable], support, lat, lon
                )
                for band in BANDS:
                    power = mean_power.sel(band=band)
                    summary.append(
                        dict(
                            period=period,
                            source=source,
                            variable=variable,
                            region=region,
                            band=band,
                            units=units,
                            mean_variance=float(power.mean("member")),
                            spatial_rms_amplitude=float(np.sqrt(power.mean("member"))),
                            min_member_variance=float(power.min()),
                            max_member_variance=float(power.max()),
                            fraction_of_welch_power=float(
                                power.mean("member")
                                / mean_power.sum("band").mean("member")
                            ),
                        )
                    )
    print(f"Computed common-support band variance: {variable}", flush=True)
    del raw, anomaly, pieces
save_dataset(
    xr.Dataset(supports).assign_attrs(identity_sha256=identity),
    OUTPUT / "common_support.nc",
)
table = pd.DataFrame(summary)
table.to_csv(OUTPUT / "variance_summary.csv", index=False)

lag_rows, phase_rows, fidelity = [], [], []
relationships = {}
edges = np.linspace(-3.6, 3.6, 10)
reference_scale = {
    name: float(value.std("time").mean("member"))
    for name, value in indices["1966-1995", "reference"].data_vars.items()
}
for first, last in PERIODS:
    period = f"{first}-{last}"
    destination = OUTPUT / period / "recharge"
    destination.mkdir(parents=True, exist_ok=True)
    for source in LABELS:
        data = indices[period, source]
        data.attrs.update(
            identity_sha256=identity,
            area_definition="5-degree averages of fixed native support with wet-area weights",
            anomaly_definition="Ensemble-mean residuals with sqrt(N/(N-1)); AE uses reference mean",
        )
        save_dataset(data, destination / f"{source}_indices.nc")
        for pair, (driver, response, label) in PAIRS.items():
            for season in ("all", "DJF", "MAM", "JJA", "SON"):
                result = lag_relationship(
                    data[driver],
                    data[response],
                    season=None if season == "all" else season,
                )
                result.attrs.update(
                    identity_sha256=identity,
                    driver=driver,
                    response=response,
                    slope_units=f"{data[response].attrs['units']} / {data[driver].attrs['units']}",
                )
                relationships[period, source, pair, season] = result
                save_dataset(result, destination / f"{source}_{pair}_{season}.nc")
                for member in result.member.values:
                    one = result.sel(member=member)
                    for lag in (-12, -6, 0, 6, 12):
                        lag_rows.append(
                            dict(
                                period=period,
                                source=source,
                                pair=pair,
                                season=season,
                                member=int(member),
                                lag=int(lag),
                                correlation=float(one.correlation.sel(lag=lag)),
                                slope=float(one.slope.sel(lag=lag)),
                            )
                        )
        for name in ("nino34", "ohc300", "d20", "tilt", "wind"):
            if source != "ae":
                continue
            ae = data[name].isel(member=0)
            ref = indices[period, "reference"][name].isel(member=0)
            error = ae - ref
            fidelity.append(
                dict(
                    period=period,
                    index=name,
                    units=ae.attrs["units"],
                    correlation=float(np.corrcoef(ae, ref)[0, 1]),
                    ae_std=float(ae.std()),
                    ref_member_std=float(ref.std()),
                    error_mean=float(error.mean()),
                    error_std=float(error.std()),
                    seasonal_error_std=float(
                        error.groupby("time.month").mean("time").std("month")
                    ),
                )
            )
    for heat, heat_label in (
        ("ohc300", "Equatorial OHC300"),
        ("d20", "Equatorial D20"),
    ):
        flows = {}
        for source in LABELS:
            data = indices[period, source]
            flow = phase_flow(
                data.nino34,
                data[heat],
                reference_scale["nino34"],
                reference_scale[heat],
                edges,
            )
            flow.attrs["identity_sha256"] = identity
            save_dataset(flow, destination / f"{source}_{heat}_phase_flow.nc")
            flows[source] = flow
            for member in data.member.values:
                t, h = data.nino34.sel(member=member), data[heat].sel(member=member)
                phase_rows.append(
                    dict(
                        period=period,
                        source=source,
                        heat_index=heat,
                        member=int(member),
                        temperature_std=float(t.std()),
                        heat_std=float(h.std()),
                        contemporaneous_correlation=float(np.corrcoef(t, h)[0, 1]),
                        normalized_rotation=float(flow.rotation.sel(member=member)),
                    )
                )
        plot_phase_planes(
            flows, LABELS, destination / f"{heat}_phase_plane", heat_label, period
        )
    local = {
        (source, pair, season): relationships[period, source, pair, season]
        for source in LABELS
        for pair in PAIRS
        for season in ("all", "DJF", "MAM", "JJA", "SON")
    }
    plot_lag_relationships(
        local, PAIRS, LABELS, COLORS, destination / "lag_relationships", period
    )
    plot_lag_relationships(
        local,
        PAIRS,
        LABELS,
        COLORS,
        destination / "seasonal_heat_lead",
        period,
        seasonal=True,
    )
    print(f"Finished recharge diagnostics: {period}", flush=True)
pd.DataFrame(lag_rows).to_csv(OUTPUT / "recharge_lag_metrics.csv", index=False)
pd.DataFrame(phase_rows).to_csv(OUTPUT / "phase_metrics.csv", index=False)
pd.DataFrame(fidelity).to_csv(OUTPUT / "ae_recharge_fidelity.csv", index=False)

# Physical SD maps use a shared scale across sources within each timescale.
# The slow remainder is saved, but its few cycles do not merit a primary map.
for first, last in PERIODS:
    period = f"{first}-{last}"
    destination = OUTPUT / period / "variance"
    for variable in PLOT_VARIABLES:
        if all(
            (destination / f"{variable}_band_sd.{extension}").exists()
            for extension in ("png", "pdf")
        ):
            continue
        fields = [
            [
                np.sqrt(
                    products[period, source, variable]
                    .variance.sel(band=band)
                    .mean("member")
                )
                for source in LABELS
            ]
            for band in BANDS[:3]
        ]
        plot_teleconnection_panels(
            BAND_LABELS[:3],
            list(LABELS.values()),
            fields,
            [CONVERSIONS[variable][1]] * 3,
            destination / f"{variable}_band_sd",
            f"{variable}: band-limited standard deviation | {period}\nEnsemble-mean residuals; fixed common support; area-averaged 5° fields",
            symmetric=False,
        )
    ratio_fields = []
    for variable in PLOT_VARIABLES:
        row = []
        for source, baseline in (
            ("ae", "reference"),
            ("diffusion", "ae"),
            ("constant", "ae"),
        ):
            x = (
                products[period, source, variable]
                .variance.sel(band="2-7_years")
                .mean("member")
            )
            y = (
                products[period, baseline, variable]
                .variance.sel(band="2-7_years")
                .mean("member")
            )
            floor = float(y.quantile(0.99)) * 1e-3
            row.append((x / y).where(y > floor))
        ratio_fields.append(row)
    plot_variance_ratios(
        PLOT_VARIABLES,
        ["AE / E3SM", "Rising CO₂ / AE", "348 ppm / AE"],
        ratio_fields,
        destination / "interannual_variance_ratios",
        f"2–7-year variance ratios | {period}\nConstant CO₂ is a stationary control; its future climate need not match the forced AE. Near-zero denominators masked.",
    )
    print(f"Finished spatial variance maps: {period}", flush=True)

ratios = []
for (period, source, variable, region, band), group in table.groupby(
    ["period", "source", "variable", "region", "band"]
):
    if source == "reference":
        continue
    comparisons = [("reference" if source == "ae" else "ae", period)]
    if source == "constant" and period == "2071-2100":
        comparisons += [("ae", "1966-1995"), ("constant", "1966-1995")]
    for baseline, baseline_period in comparisons:
        base = table[
            (table.source == baseline)
            & (table.period == baseline_period)
            & (table.variable == variable)
            & (table.region == region)
            & (table.band == band)
        ].mean_variance.iloc[0]
        ratio = group.mean_variance.iloc[0] / base
        ratios.append(
            dict(
                period=period,
                source=source,
                baseline=baseline,
                baseline_period=baseline_period,
                variable=variable,
                region=region,
                band=band,
                variance_ratio=ratio,
                amplitude_ratio=np.sqrt(ratio),
            )
        )
ratios = pd.DataFrame(ratios)
ratios.to_csv(OUTPUT / "variance_ratios.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
for ax, (first, last) in zip(axes, PERIODS):
    period = f"{first}-{last}"
    rows = ratios[
        (ratios.source == "diffusion")
        & (ratios.period == period)
        & (ratios.baseline == "ae")
        & (ratios.region == "tropical_pacific")
    ]
    matrix = rows.pivot(
        index="variable", columns="band", values="variance_ratio"
    ).reindex(index=VARIABLES, columns=BANDS)
    mesh = ax.imshow(np.log2(matrix), cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    for i in range(len(VARIABLES)):
        for j in range(4):
            value = matrix.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(np.log2(value)) > 1.7 else "black",
            )
    ax.set(
        title=period,
        yticks=range(len(VARIABLES)),
        yticklabels=VARIABLES,
        xticks=range(4),
        xticklabels=BAND_LABELS,
    )
    ax.tick_params(axis="x", rotation=30)
bar = fig.colorbar(mesh, ax=axes, shrink=0.8, label="DiT / AE variance ratio")
bar.set_ticks(range(-3, 4), labels=["⅛", "¼", "½", "1", "2", "4", "8"])
fig.suptitle(
    "Tropical Pacific field variance: where is the power missing?\nArea-weighted local variance, 20°S–20°N, 120°E–80°W; >7-year estimates have few cycles",
    fontsize=12,
)
save_figure(fig, OUTPUT / "variance_summary")
print(f"Completed: {OUTPUT}", flush=True)
