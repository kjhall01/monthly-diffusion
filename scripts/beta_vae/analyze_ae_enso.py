"""Compare ENSO in the saved AE reconstructions and their original reference."""

import sys
import json
import logging
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from workflows.run_files import check_script_arguments, model_identity, file_digest
from workflows.data.run_data import reference_path
from workflows.data.dataloader import normalized_unit_name
from workflows.analysis.archives import ClimateArchive
from workflows.analysis.trajectory import complete_period
from workflows.analysis.enso_diversity import (
    extract_boxes,
    extract_reconstruction_boxes,
)
from workflows.analysis.enso_comparison import enso_statistics, plot_enso_comparison
from workflows.analysis.ensemble_enso import (
    reference_ensemble_boxes,
    regional_ensemble_anomalies,
)
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.model_comparison import guard_cache

check_script_arguments()

RUN_DIR = Path(
    Path(__file__).resolve().parents[2]
    / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
)
INPUT = RUN_DIR / "ae_reconstruction"
RAW_OUTPUT = RUN_DIR / "analysis/ae/enso"
OUTPUT = RUN_DIR / "analysis/ae/enso_ensemble_mean"
REFERENCE_DIRECTORY = (
    Path(__file__).resolve().parents[2].parent
    / "monthly-diffusion-data/data/e3smv2-five-member-1850-2100/regular_latlon_1deg"
)
REFERENCE_PATHS = [
    REFERENCE_DIRECTORY / f"e3smv2_monthly_1deg_r{i}i1p1f1_185001-210012.nc"
    for i in range(1, 6)
]
# The reference ensemble is unchanged. Reuse its small, provenance-checked
# regional cache when available instead of reading all five SST files again.
SHARED_REFERENCE_CACHE = (
    Path(__file__).resolve().parents[2]
    / "runs/ae_m432_bypass_w32_half_ice/analysis/ae/enso_ensemble_mean/reference_ensemble_raw_sst_boxes.nc"
)
PERIODS = ((1861, 1900), (1966, 1995), (2071, 2100))
SUPPORT_YEARS = (1966, 2006)
SEGMENT_MONTHS = 240
MAX_LAG_MONTHS = 120
KDE_BANDWIDTH = 0.2  # degrees C, common to both density estimates
MAKE_PLOTS = True

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
# PDF font subsetting is routine; keep its warnings, but hide the glyph chatter.
logging.getLogger("fontTools").setLevel(logging.WARNING)
record = json.loads((INPUT / "reconstruction.json").read_text())
if record["models"] != model_identity(RUN_DIR):
    raise ValueError("AE reconstruction uses different selected checkpoints")
if (
    Path(record["source"]["state_zarr"]).resolve()
    != Path(reference_path(RUN_DIR)).resolve()
):
    raise ValueError("Reference source differs from the reconstruction archive")
reference = ClimateArchive([reference_path(RUN_DIR)])
if normalized_unit_name(reference.units["sst"]) != normalized_unit_name("degC"):
    raise ValueError("ENSO analysis requires SST in Celsius")
span = (min(years[0] for years in PERIODS), max(years[1] for years in PERIODS))
complete_period(reference.time, span)
for years in PERIODS:
    count = complete_period(reference.time, years).size
    if count < SEGMENT_MONTHS or count <= MAX_LAG_MONTHS:
        raise ValueError(
            "Analysis periods must cover the requested spectrum/ACF lengths"
        )

OUTPUT.mkdir(parents=True, exist_ok=True)
provenance = dict(
    reference=str(reference.paths[0]),
    reconstruction_archive=str(INPUT.resolve()),
    ocean_checkpoint_sha256=record["models"]["ocean"]["model.pt"],
    reconstruction_record_sha256=file_digest(INPUT / "reconstruction.json"),
    interpretation="Reconstruction of supplied states, not a free-running ENSO forecast",
)
guard_cache(
    RAW_OUTPUT / "identity.json",
    dict(provenance, span=span, support_years=SUPPORT_YEARS),
)
raw_paths = {
    name: RAW_OUTPUT / f"{name}_raw_sst_boxes.nc"
    for name in ("reference", "reconstruction")
}
support_path = RAW_OUTPUT / "sst_support.nc"
if support_path.exists() and all(path.exists() for path in raw_paths.values()):
    # Keep the raw files byte-for-byte: the final comparison records their hashes.
    raw = {name: xr.load_dataset(path) for name, path in raw_paths.items()}
    support = xr.load_dataset(support_path).sst_support.astype(bool)
    for boxes in raw.values():
        if any(boxes.attrs.get(key) != value for key, value in provenance.items()):
            raise ValueError("Cached AE SST indices have different provenance")
    raw_reference, raw_reconstruction = raw["reference"], raw["reconstruction"]
else:
    raw_reference, support = extract_boxes(reference, reference, span, SUPPORT_YEARS)
    raw_reconstruction = extract_reconstruction_boxes(INPUT, support, span)
    raw_reference = raw_reference.assign_coords(member=[0])
    raw = {"reference": raw_reference, "reconstruction": raw_reconstruction}
    for name, boxes in raw.items():
        boxes.attrs.update(provenance)
        save_dataset(boxes, raw_paths[name])
    save_dataset(support.astype("int8").to_dataset(), support_path)
reference_cache = OUTPUT / "reference_ensemble_raw_sst_boxes.nc"
if (
    not reference_cache.exists()
    and not reference_cache.with_suffix(".json").exists()
    and SHARED_REFERENCE_CACHE.exists()
    and SHARED_REFERENCE_CACHE.with_suffix(".json").exists()
):
    for suffix in (".json", ".nc"):
        shutil.copyfile(
            SHARED_REFERENCE_CACHE.with_suffix(suffix),
            reference_cache.with_suffix(suffix),
        )
# This checks source paths, sizes, modification times, dates and the exact
# support mask before using the copied cache.
reference_boxes = reference_ensemble_boxes(
    REFERENCE_PATHS,
    support,
    span,
    reference_cache,
)
provenance["anomaly_definition"] = (
    "Paired r1 reference/AE minus the same five-member E3SM mean; no seasonal or trend fit"
)


if MAKE_PLOTS:
    fig, axes = plt.subplots(
        len(PERIODS), 1, figsize=(14, 3.5 * len(PERIODS)), squeeze=False
    )
rows = []
for panel, years in enumerate(PERIODS):
    out = OUTPUT / f"{years[0]}-{years[1]}"
    out.mkdir(exist_ok=True)
    indices = {}
    for name, boxes in raw.items():
        # A single reconstruction has no own ensemble. Remove the same E3SM
        # mean from reference r1 and AE r1, keeping their reconstruction errors.
        anomalies, fits = regional_ensemble_anomalies(
            complete_period(boxes, years),
            ensemble=complete_period(reference_boxes, years),
        )
        indices[name] = anomalies.nino34.assign_attrs(anomalies.attrs)
        anomalies.attrs.update(provenance)
        fits.attrs.update(provenance)
        save_dataset(anomalies, out / f"{name}_indices.nc")
        save_dataset(fits, out / f"{name}_removed_ensemble_mean.nc")
    bound = (
        max(float(np.abs(index).max()) for index in indices.values())
        + 3 * KDE_BANDWIDTH
    )
    statistics = {}
    for name, index in indices.items():
        stats = enso_statistics(
            index,
            density_grid=np.linspace(-bound, bound, 601),
            bandwidth_degC=KDE_BANDWIDTH,
            segment_months=SEGMENT_MONTHS,
            max_lag=MAX_LAG_MONTHS,
        )
        stats.attrs.update(provenance, period=f"{years[0]}-{years[1]}")
        statistics[name] = stats
        save_dataset(stats, out / f"{name}_statistics.nc")

    a, b = xr.align(indices["reference"], indices["reconstruction"], join="exact")
    raw_a = complete_period(raw_reference, years).nino34
    raw_b = complete_period(raw_reconstruction, years).nino34
    reference_stats = statistics["reference"]
    reconstructed_stats = statistics["reconstruction"]
    band = (reference_stats.frequency >= 1 / 7) & (reference_stats.frequency <= 1 / 2)
    band_power_ratio = float(
        reconstructed_stats.psd.where(band, drop=True).sum()
        / reference_stats.psd.where(band, drop=True).sum()
    )
    acf_difference = reconstructed_stats.acf - reference_stats.acf
    # Secondary diagnostic only: quantify residual seasonal-cycle errors after
    # reference ensemble-mean removal. The main indices/plots stay unchanged.
    reference_monthly = a.groupby("time.month").mean("time")
    reconstructed_monthly = b.groupby("time.month").mean("time")
    reference_deseasoned = a.groupby("time.month") - reference_monthly
    reconstructed_deseasoned = b.groupby("time.month") - reconstructed_monthly
    rows.append(
        dict(
            period=f"{years[0]}-{years[1]}",
            correlation=float(xr.corr(a, b, dim="time").mean()),
            reference_std_degC=float(a.std()),
            reconstruction_std_degC=float(b.std()),
            amplitude_ratio=float(b.std() / a.std()),
            anomaly_rmse_degC=float(np.sqrt(((b - a) ** 2).mean())),
            raw_mean_bias_degC=float((raw_b - raw_a).mean()),
            raw_rmse_degC=float(np.sqrt(((raw_b - raw_a) ** 2).mean())),
            power_ratio_2_to_7_years=band_power_ratio,
            reference_acf_12_months=float(
                reference_stats.acf.sel(lag_months=12).mean()
            ),
            reconstruction_acf_12_months=float(
                reconstructed_stats.acf.sel(lag_months=12).mean()
            ),
            reference_acf_24_months=float(
                reference_stats.acf.sel(lag_months=24).mean()
            ),
            reconstruction_acf_24_months=float(
                reconstructed_stats.acf.sel(lag_months=24).mean()
            ),
            acf_rmse_first_24_months=float(
                np.sqrt((acf_difference.sel(lag_months=slice(0, 24)) ** 2).mean())
            ),
            reference_monthly_mean_variance_fraction=float(
                reference_monthly.var() / a.var()
            ),
            reconstruction_monthly_mean_variance_fraction=float(
                reconstructed_monthly.var() / b.var()
            ),
            secondary_deseasoned_correlation=float(
                xr.corr(
                    reference_deseasoned, reconstructed_deseasoned, dim="time"
                ).mean()
            ),
            secondary_deseasoned_sd_ratio=float(
                reconstructed_deseasoned.std() / reference_deseasoned.std()
            ),
        )
    )
    if MAKE_PLOTS:
        plot_enso_comparison(
            statistics,
            {
                "sources": {
                    "reference": {"color": "black", "label": "Reference"},
                    "reconstruction": {
                        "color": "tab:orange",
                        "label": "AE reconstruction",
                    },
                },
                "segment_months": SEGMENT_MONTHS,
                "max_lag_months": MAX_LAG_MONTHS,
                "dpi": 180,
                "figsize": [17.6, 5.2],
                "top": 0.80,
                "anomaly_label": "Time-matched reference ensemble mean removed; no seasonal or trend fit",
            },
            out / "enso_comparison",
            years,
        )
        ax = axes[panel, 0]
        ax.plot(a.time, a.isel(member=0), color="black", lw=0.8, label="Reference")
        ax.plot(
            b.time,
            b.isel(member=0),
            color="tab:orange",
            lw=0.8,
            label="AE reconstruction",
        )
        ax.set_title(
            f"Niño-3.4, {years[0]}–{years[1]} | r={rows[-1]['correlation']:.3f} | "
            f"SD ratio={rows[-1]['amplitude_ratio']:.3f} | anomaly RMSE={rows[-1]['anomaly_rmse_degC']:.3f} °C"
        )
        ax.set_ylabel("SST anomaly (°C)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="upper right")
    logging.info("Saved AE ENSO comparison for %s--%s", *years)

summary = pd.DataFrame(rows)
summary.to_csv(OUTPUT / "summary.csv", index=False)
if MAKE_PLOTS:
    axes[-1, 0].set_xlabel("Year")
    fig.tight_layout()
    fig.savefig(OUTPUT / "nino34_reconstruction.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
print(summary.to_string(index=False), flush=True)
reference.close()
print(f"Saved diagnostics: {OUTPUT}", flush=True)
