"""Apply the EXISTING historical Niño readouts to paired forced/stationary runs.

No probe refitting and no physical decoding. Remove each run's own ensemble
mean at each month, then compute temporal statistics separately per member.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import load_checkpoint, file_digest, model_identity
from monthly_diffusion.rollout import co2_values
from workflows.data.run_data import load_run_co2
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.enso_decoder_gain import predict_readout, ensemble_index
from workflows.analysis.spectra import lag_autocorrelation, temporal_spectrum
from workflows.analysis.long_rollout import save_dataset

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
ARCHIVES = dict(
    forced=RUN / "ar_latents_1966_2100_31nfe",
    stationary=RUN / "ar_latents_constant_co2_1966_2100_31nfe",
)
PROBES = RUN / "analysis/enso_latent_decoder/historical_readouts.pt"
OUTPUT = RUN / "analysis/constant_co2_control"
FIRST_YEAR, LAST_YEAR = 1966, 2100
PERIODS = (
    (1966, 1995),
    (1971, 2000),
    (1996, 2025),
    (2026, 2055),
    (2056, 2085),
    (2071, 2100),
)
WINDOW_YEARS = 30

torch.set_num_threads(2)
OUTPUT.mkdir(parents=True, exist_ok=True)
records = {
    name: json.loads((path / "identity.json").read_text())
    for name, path in ARCHIVES.items()
}
constant = records["stationary"]["constant_co2_ppm"]
if any(
    record["models"] != model_identity(RUN, diffusion=True)
    for record in records.values()
):
    raise ValueError("Selected weights differ from the archived experiment")
if records["stationary"]["original_archive_sha256"] != file_digest(
    ARCHIVES["forced"] / "identity.json"
):
    raise ValueError("Control does not match the original forced rollout")
if records["stationary"]["original_initial_state_sha256"] != file_digest(
    ARCHIVES["forced"] / "initial_state.pt"
):
    raise ValueError("Control has different initial histories")
probe_identity = json.loads((PROBES.parent / "identity.json").read_text())
if probe_identity["models"] != model_identity(RUN, diffusion=True):
    raise ValueError("Readout diagnostic belongs to different models")
guard_cache(
    OUTPUT / "identity.json",
    dict(
        archives={
            name: file_digest(path / "identity.json") for name, path in ARCHIVES.items()
        },
        probes=file_digest(PROBES),
        periods=PERIODS,
        rolling_window_years=WINDOW_YEARS,
        members=3,
        interpretation="Fixed historical AE readout in degree-C equivalents; not physical decoder output",
        anomalies="Each run's time-matched member mean removed, sqrt(N/(N-1)); no seasonal/trend fit",
    ),
)
probes = load_checkpoint(PROBES)
forcing = load_run_co2(AE_RUN)
series = {}
noise_checks = 0
for source, archive in ARCHIVES.items():
    pieces = []
    archive_digest = file_digest(archive / "identity.json")
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        saved = load_checkpoint(archive / f"year-{year}.pt")
        if (
            saved["identity_sha256"] != archive_digest
            or saved["restart"]["step"] != (year - FIRST_YEAR + 1) * 12
        ):
            raise ValueError(f"Archive identity/chronology mismatch: {source}/{year}")
        if source == "stationary":
            original_path = ARCHIVES["forced"] / f"year-{year}.pt"
            if not saved["paired_noise_verified"] or saved[
                "paired_year_sha256"
            ] != file_digest(original_path):
                raise ValueError("Original paired archive changed")
            torch.testing.assert_close(
                saved["noise"], load_checkpoint(original_path)["noise"], rtol=0, atol=0
            )
            noise_checks += 12
        z = saved["ocean"].transpose("time", "member", "node", "channel")
        np.testing.assert_array_equal(
            z.time, pd.date_range(f"{year}-01", periods=12, freq="MS")
        )
        pieces.append(z)
    z = xr.concat(pieces, "time")
    t, members, nodes, channels = z.shape
    if members != 3 or t != 1620 or not np.isfinite(z).all():
        raise ValueError("Require three complete 135-year latent trajectories")
    ppm = co2_values(constant if source == "stationary" else forcing, z.time).values
    for name, probe in probes.items():
        projected = predict_readout(
            probe,
            z.values.reshape(t * members, nodes, channels),
            np.repeat(z.time.dt.month.values, members),
            np.repeat(ppm, members),
        ).reshape(t, members)
        residual = ensemble_index(projected)
        series[f"{source}_{name}_raw"] = xr.DataArray(
            projected.T,
            dims=("member", "time"),
            coords=dict(member=z.member, time=z.time),
        )
        series[f"{source}_{name}"] = xr.DataArray(
            residual.T,
            dims=("member", "time"),
            coords=dict(member=z.member, time=z.time),
        )
dataset = xr.Dataset(series).assign_attrs(
    identity_sha256=file_digest(OUTPUT / "identity.json"),
    constant_co2_ppm=constant,
    units="degC-equivalent from frozen AE readout",
    paired_noise_months_verified=noise_checks,
    anomaly_definition="Own time-matched ensemble mean removed; sqrt(3/2); no fitted seasonal/trend subtraction",
    readout="Identical saved training-only coefficients in both runs; no refitting",
)
save_dataset(dataset, OUTPUT / "nino_readouts.nc")
rows, rolling = [], []
for source in ARCHIVES:
    for name in probes:
        index = dataset[f"{source}_{name}"]
        for start, end in PERIODS:
            x = index.sel(time=slice(str(start), str(end)))
            std = x.std("time")
            acf = lag_autocorrelation(x, max_lag=120, detrend="none")
            for member in x.member.values:
                rows.append(
                    dict(
                        source=source,
                        probe=name,
                        period=f"{start}-{end}",
                        member=int(member),
                        std_degC=float(std.sel(member=member)),
                        acf12=float(acf.sel(member=member, lag_months=12)),
                        acf24=float(acf.sel(member=member, lag_months=24)),
                    )
                )
        for end in range(FIRST_YEAR + WINDOW_YEARS - 1, LAST_YEAR + 1, 5):
            x = index.sel(time=slice(str(end - WINDOW_YEARS + 1), str(end)))
            acf = lag_autocorrelation(x, max_lag=24, detrend="none")
            for member in x.member.values:
                rolling.append(
                    dict(
                        source=source,
                        probe=name,
                        end_year=end,
                        member=int(member),
                        std_degC=float(x.sel(member=member).std()),
                        acf12=float(acf.sel(member=member, lag_months=12)),
                    )
                )
metrics = pd.DataFrame(rows)
metrics.to_csv(OUTPUT / "readout_metrics_members.csv", index=False)
summary = metrics.groupby(["source", "probe", "period"])[
    ["std_degC", "acf12", "acf24"]
].agg(["mean", "min", "max"])
summary.columns = ["_".join(c) for c in summary.columns]
summary.reset_index().to_csv(OUTPUT / "readout_summary.csv", index=False)
rolling = pd.DataFrame(rolling)
rolling.to_csv(OUTPUT / "readout_rolling_metrics.csv", index=False)
colors = dict(forced="#327bc3", stationary="#c47122")
labels = dict(forced="Original rising CO₂", stationary=f"Constant {constant:.1f} ppm")
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
for row, name in enumerate(probes):
    for source in ARCHIVES:
        data = rolling[(rolling.source == source) & (rolling.probe == name)]
        for column, metric in enumerate(("std_degC", "acf12")):
            values = data.pivot(index="end_year", columns="member", values=metric)
            axes[row, column].plot(
                values.index,
                values.mean(axis=1),
                color=colors[source],
                label=labels[source],
                lw=2,
            )
            axes[row, column].fill_between(
                values.index,
                values.min(axis=1),
                values.max(axis=1),
                color=colors[source],
                alpha=0.13,
            )
            axes[row, column].set_xlabel("Last year of 30-year window")
            axes[row, column].grid(alpha=0.2)
    axes[row, 0].set_ylabel("Readout SD (°C equivalent)")
    axes[row, 1].set_ylabel("Readout ACF at 12 months")
    axes[row, 1].axhline(0, color=".5", lw=0.7)
    axes[row, 0].set_title(f"{name.replace('_', ' ').title()} historical readout")
    axes[row, 1].set_title(f"{name.replace('_', ' ').title()} historical readout")
    axes[row, 0].legend(frameon=False)
fig.suptitle(
    "Does ENSO decay under stationary forcing?\nSame weights, initialization, 31 NFE and bit-identical terminal noise; member range shaded",
    fontsize=12,
)
for ext in ("png", "pdf"):
    fig.savefig(OUTPUT / f"readout_evolution.{ext}", dpi=190)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
for row, (start, end) in enumerate((PERIODS[0], PERIODS[-1])):
    for source in ARCHIVES:
        index = dataset[f"{source}_fixed"].sel(time=slice(str(start), str(end)))
        acf = lag_autocorrelation(index, max_lag=120, detrend="none")
        psd = (
            temporal_spectrum(index, dt=1 / 12, nperseg=240, noverlap=120)
            .isel(frequency=slice(1, None))
            .sortby("frequency", ascending=False)
        )
        for ax, x, y in (
            (axes[row, 0], acf.lag_months.values / 12, acf),
            (axes[row, 1], 1 / psd.frequency.values, psd),
        ):
            ax.plot(
                x, y.mean("member"), color=colors[source], label=labels[source], lw=2
            )
            ax.fill_between(
                x, y.min("member"), y.max("member"), color=colors[source], alpha=0.13
            )
            ax.grid(alpha=0.2)
            ax.set_title(f"{start}–{end}")
    axes[row, 0].set(
        xlabel="Lag (years)", ylabel="Readout autocorrelation", xlim=(0, 10)
    )
    axes[row, 0].axhline(0, color=".5", lw=0.7)
    axes[row, 1].set(
        xscale="log",
        yscale="log",
        xlabel="Period (years)",
        ylabel="Readout power (°C² equivalent year)",
    )
axes[0, 0].legend(frameon=False)
fig.suptitle(
    "Fixed historical Niño readout: temporal structure under rising versus constant CO₂",
    fontsize=12,
)
for ext in ("png", "pdf"):
    fig.savefig(OUTPUT / f"readout_acf_spectrum.{ext}", dpi=190)
plt.close(fig)
print(summary.to_string(), flush=True)
print(
    f"Verified {noise_checks} months of exactly paired terminal noise. Saved: {OUTPUT}",
    flush=True,
)
forcing.close()
