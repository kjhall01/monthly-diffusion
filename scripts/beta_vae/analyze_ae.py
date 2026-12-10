"""Physical reconstruction errors, global means, climatology and forced change."""

import sys
import json
import logging
from pathlib import Path
import dask
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import model_identity, file_digest
from workflows.data.run_data import load_reference_data, reference_path
from workflows.inference.reconstruction import open_reconstruction
from workflows.analysis.trajectory import compare_trajectories
from workflows.analysis.trajectory_plots import plot_series, plot_maps
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.spatial import weighted_mean

RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
INPUT = RUN / "ae_reconstruction"
OUTPUT = RUN / "analysis/ae"
BASELINE = (1966, 2006)
EARLY, LATE = (1966, 1995), (2071, 2100)  # match the half-ice future check
WORKERS = 4
logging.getLogger("fontTools").setLevel(logging.WARNING)
record = json.loads((INPUT / "reconstruction.json").read_text())
if record["models"] != model_identity(RUN):
    raise ValueError("Selected AEs changed since reconstruction")
guard_cache(
    OUTPUT / "identity.json",
    dict(
        reconstruction_sha256=file_digest(INPUT / "reconstruction.json"),
        baseline=BASELINE,
        early=EARLY,
        late=LATE,
    ),
)
identity = file_digest(OUTPUT / "identity.json")
a, o, _ = load_reference_data(RUN)
reference = xr.merge([a, o], join="exact")
generated = open_reconstruction(INPUT)
reference = reference.sel(time=generated.time)
if not np.array_equal(
    generated.time.values.astype("datetime64[ns]"),
    np.asarray(record["times"], dtype="datetime64[ns]"),
):
    raise ValueError("Finish the full reconstruction archive before analysis")
variables = [name for names in record["variables"].values() for name in names]
rows = []
for variable in variables:
    series_path, maps_path = [
        OUTPUT / f"{variable}_{kind}.nc" for kind in ("series", "maps")
    ]
    if series_path.exists() and maps_path.exists():
        series, maps = xr.load_dataset(series_path), xr.load_dataset(maps_path)
        if any(x.attrs.get("identity_sha256") != identity for x in (series, maps)):
            raise ValueError(f"Cached analysis has different provenance: {variable}")
    else:
        print(f"Analyzing AE {variable}", flush=True)
        with dask.config.set(scheduler="threads", num_workers=WORKERS):
            series, maps = compare_trajectories(
                reference[variable],
                generated[variable],
                reconstruction=True,
                baseline=BASELINE,
                early=EARLY,
                late=LATE,
            )
        for result in (series, maps):
            result.attrs.update(
                identity_sha256=identity,
                source=str(reference_path(RUN)),
                generated_archive=str(INPUT),
            )
        save_dataset(series, series_path)
        save_dataset(maps, maps_path)
    plot_series(series, OUTPUT / f"{variable}_series.png")
    plot_maps(maps, OUTPUT / f"{variable}_maps.png")
    # A fixed common spatial domain prevents changing data validity from being
    # counted as forced change. Source units are retained (e.g. kg/m2/s for rain).
    support = maps.valid_months == len(series.time)
    response_reference = float(weighted_mean(maps.reference_response.where(support)))
    response_ae = float(weighted_mean(maps.generated_response.where(support)))
    for label, years in (("historical", EARLY), ("future", LATE)):
        period = series.sel(time=slice(str(years[0]), str(years[1])))
        rows.append(
            dict(
                variable=variable,
                units=series.attrs["units"],
                period=label,
                years=f"{years[0]}-{years[1]}",
                physical_rmse=float(np.sqrt((period.global_rmse**2).mean())),
                global_bias=float(period.global_bias.mean()),
                reference_response=response_reference,
                ae_response=response_ae,
                response_error=response_ae - response_reference,
                response_support_cells=int(support.sum()),
            )
        )
summary = pd.DataFrame(rows)
summary.to_csv(OUTPUT / "summary.csv", index=False)
# Compact ocean overviews alongside the detailed per-variable figures.
ocean_variables = record["variables"]["ocean"]
for quantity, title in (
    ("mean", "Raw global annual means"),
    ("anomaly", "Global annual anomalies; 1966–2006 monthly climatology removed"),
    ("rmse", "Annual area-weighted reconstruction RMSE"),
):
    fig, axes = plt.subplots(
        (len(ocean_variables) + 1) // 2,
        2,
        figsize=(13, 2.8 * ((len(ocean_variables) + 1) // 2)),
        squeeze=False,
        sharex=True,
        layout="constrained",
    )
    for ax, variable in zip(axes.flat, ocean_variables):
        series = xr.load_dataset(OUTPUT / f"{variable}_series.nc")
        if quantity == "rmse":
            annual = (series.global_rmse**2).groupby("time.year").mean() ** 0.5
            ax.plot(annual.year, annual, color="tab:blue", lw=1)
        else:
            for source, label, color in (
                ("reference", "Reference", "black"),
                ("generated", "Beta-VAE posterior mean", "tab:blue"),
            ):
                annual = (
                    series[f"{source}_global_{quantity}"].groupby("time.year").mean()
                )
                ax.plot(annual.year, annual, color=color, lw=1, label=label)
        ax.axvspan(1966, 2006, color="gray", alpha=0.12)
        ax.set_title(variable)
        ax.set_ylabel(series.attrs["units"])
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(ocean_variables) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Year")
    if quantity != "rmse":
        axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Beta-VAE 0.01 ocean AE · {title}\nShading: training period")
    fig.savefig(OUTPUT / f"ocean_global_{quantity}.png", dpi=180)
    plt.close(fig)
print(summary.to_string(index=False), flush=True)
generated.close()
a.close()
o.close()
print(f"AE diagnostics: {OUTPUT}", flush=True)
