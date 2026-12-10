"""Separate ENSO latent variability from decoder sensitivity in the mean-only run.

Use saved trajectories, a historical AE readout, and eight decoder interventions.
No retraining or new autonomous rollout. The AE posterior mean is the baseline.
"""

import sys
import json
import logging
import fcntl
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import (
    load_checkpoint,
    load_latents,
    file_digest,
    model_identity,
    atomic_save,
)
from monthly_diffusion.loading import load_autoencoder
from monthly_diffusion.rollout import co2_values
from workflows.data.run_data import load_run_co2
from workflows.analysis.initialization_controls import (
    check_reconstruction,
    read_ae_latents,
)
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.regional_decoder import SSTBoxDecoder
from workflows.analysis.enso_decoder_gain import (
    calendar_forcing,
    fit_readout,
    predict_readout,
    fit_enso_direction,
    ensemble_index,
    log_variance_contributions,
)
from workflows.analysis.spectra import lag_autocorrelation

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
ARCHIVE = RUN / "ar_latents_1966_2100_31nfe"
OUTPUT = RUN / "analysis/enso_latent_decoder"
PERIODS = {"historical": (1966, 1995), "future": (2071, 2100)}
THREADS, BATCH_SIZE = 2, 8  # CPU only; leave any accelerator training alone.
PERTURBATION = 0.25  # +/- training-associated latent change per 0.25°C Niño3.4.
GAIN_YEARS = (0, 14, 29)  # All twelve months in three years of each period.

torch.set_num_threads(THREADS)
logging.basicConfig(level=logging.WARNING)
logging.getLogger("fontTools").setLevel(logging.WARNING)
OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / "analysis.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
forcing = load_run_co2(AE_RUN)
check_reconstruction(AE_RUN, forcing)
cache = load_latents(AE_RUN, "ocean")
raw_ae = xr.load_dataset(AE_RUN / "analysis/ae/enso/reconstruction_raw_sst_boxes.nc")
support = xr.load_dataset(
    AE_RUN / "analysis/ae/enso/sst_support.nc"
).sst_support.astype(bool)
guard_cache(
    OUTPUT / "identity.json",
    dict(
        models=model_identity(RUN, diffusion=True),
        ocean_latents=file_digest(AE_RUN / "ocean/latents.pt"),
        reconstruction=file_digest(AE_RUN / "ae_reconstruction/reconstruction.json"),
        ae_indices=file_digest(
            AE_RUN / "analysis/ae/enso/reconstruction_raw_sst_boxes.nc"
        ),
        support=file_digest(AE_RUN / "analysis/ae/enso/sst_support.nc"),
        archive=file_digest(ARCHIVE / "identity.json"),
        shards={
            str(y): file_digest(ARCHIVE / f"year-{y}.pt")
            for start, end in PERIODS.values()
            for y in range(start, end + 1)
        },
        script=file_digest(Path(__file__)),
        helper=file_digest(ROOT / "workflows/analysis/enso_decoder_gain.py"),
        periods=PERIODS,
        perturbation=PERTURBATION,
        gain_years=GAIN_YEARS,
        method="Saved posterior means; training-only probes; exact member-mean removal for rollout interventions",
    ),
)

train_time = pd.DatetimeIndex(cache["training_time"].values)
train_ppm = co2_values(forcing, cache["training_time"]).values
train_y = raw_ae.nino34.sel(time=train_time).transpose("time", "member").values[:, 0]
val_time = pd.DatetimeIndex(cache["validation_time"].values)
val_ppm = co2_values(forcing, cache["validation_time"]).values
val_y = raw_ae.nino34.sel(time=val_time).transpose("time", "member").values[:, 0]
probes, skill = {}, []
for seasonal, name in ((False, "fixed"), (True, "calendar_varying")):
    probe = fit_readout(
        cache["training"].numpy(),
        train_y,
        train_time.month,
        train_ppm,
        train_time.year,
        seasonal=seasonal,
    )
    probes[name] = probe
    for split in ("selected_blocked_cv", "independent_1958_1965"):
        if split == "selected_blocked_cv":
            predicted, truth = probe["cv_prediction"], probe["cv_target"]
        else:
            predicted = predict_readout(
                probe, cache["validation"].numpy(), val_time.month, val_ppm
            )
            truth = (
                val_y
                - (
                    calendar_forcing(val_time.month, val_ppm) @ probe["target_nuisance"]
                )[:, 0]
            )
        skill.append(
            dict(
                probe=name,
                split=split,
                penalty=probe["penalty"],
                correlation=float(np.corrcoef(predicted, truth)[0, 1]),
                r_squared=float(1 - np.mean((predicted - truth) ** 2) / np.var(truth)),
                rmse_degC=float(np.sqrt(np.mean((predicted - truth) ** 2))),
            )
        )
atomic_save(probes, OUTPUT / "historical_readouts.pt")
pd.DataFrame(skill).to_csv(OUTPUT / "probe_skill.csv", index=False)
print(
    "Historical AE Niño readout (calendar/log-CO2 nuisance fitted inside training folds):",
    flush=True,
)
print(pd.DataFrame(skill).to_string(index=False), flush=True)

states, dates, ppm, existing = {}, {}, {}, {}
for period, (start, end) in PERIODS.items():
    times = pd.date_range(f"{start}-01", f"{end}-12", freq="MS")
    dates[period] = times.values
    ppm[period] = co2_values(forcing, xr.DataArray(times, dims="time")).values
    if times.isin(train_time).all():
        encoded = cache["training"][train_time.get_indexer(times)].numpy()
    else:
        encoded = np.concatenate(
            [read_ae_latents(AE_RUN, year)[1].values for year in range(start, end + 1)]
        )
    generated, physical = [], []
    for year in range(start, end + 1):
        saved = load_checkpoint(ARCHIVE / f"year-{year}.pt")
        z = saved["ocean"].transpose("time", "member", "node", "channel")
        np.testing.assert_array_equal(
            z.time, pd.date_range(f"{year}-01", periods=12, freq="MS")
        )
        generated.append(z.values)
        ds = xr.load_dataset(RUN / f"analysis/series_cache/diffusion/{year}.nc")
        physical.append(ds.nino34.transpose("time", "member").values)
    states[period] = dict(ae=encoded[:, None], diffusion=np.concatenate(generated))
    existing[period] = np.concatenate(physical)
    print(f"Read {period}: {len(times)} months, three generated members", flush=True)

probe_rows = []
for period in PERIODS:
    months = pd.DatetimeIndex(dates[period]).month.to_numpy()
    for source, z in states[period].items():
        t, members, nodes, channels = z.shape
        for name, probe in probes.items():
            projection = predict_readout(
                probe,
                z.reshape(t * members, nodes, channels),
                np.repeat(months, members),
                np.repeat(ppm[period], members),
            ).reshape(t, members)
            if source == "diffusion":
                residual = ensemble_index(projection)
                physical = ensemble_index(existing[period])
                treatment = "exact own ensemble mean removed; sqrt(N/(N-1))"
            else:
                # A single encoded trajectory has no latent ensemble mean.
                # Remove the period's calendar/forcing fit from BOTH scalar
                # series solely to assess transfer of the fixed readout.
                physical = (
                    raw_ae.nino34.sel(time=dates[period])
                    .transpose("time", "member")
                    .values
                )
                d = calendar_forcing(months, ppm[period])
                residual = (
                    projection - d @ np.linalg.lstsq(d, projection, rcond=None)[0]
                )
                physical = physical - d @ np.linalg.lstsq(d, physical, rcond=None)[0]
                treatment = "probe-only: period month/log-CO2 residuals; not the official ensemble ENSO statistic"
            index = xr.DataArray(
                residual.T, dims=("member", "time"), coords=dict(time=dates[period])
            )
            acf = lag_autocorrelation(index, max_lag=24, detrend="none")
            probe_rows.append(
                dict(
                    period=period,
                    source=source,
                    probe=name,
                    readout_std_degC=float(residual.std(axis=0).mean()),
                    decoded_std_degC=float(physical.std(axis=0).mean()),
                    correlation=float(
                        np.corrcoef(residual.ravel(), physical.ravel())[0, 1]
                    ),
                    acf12=float(acf.sel(lag_months=12).mean()),
                    treatment=treatment,
                )
            )
pd.DataFrame(probe_rows).to_csv(OUTPUT / "latent_readout.csv", index=False)
print(
    pd.DataFrame(probe_rows).drop(columns="treatment").to_string(index=False),
    flush=True,
)

ae, metadata = load_autoencoder(AE_RUN, "ocean", device="cpu", return_metadata=True)
example = np.stack([states[p]["ae"][0, 0] for p in PERIODS])
decoder = SSTBoxDecoder(
    ae,
    metadata["statics"],
    support,
    example,
    [dates[p][0] for p in PERIODS],
    [ppm[p][0] for p in PERIODS],
    batch_size=BATCH_SIZE,
)
nino = decoder.names.index("nino34")
print(
    f"Regional decoder verified against full grid: maximum error {decoder.crop_max_error:.3g} °C",
    flush=True,
)

# Hold calendar exactly fixed. The eight combinations separately change the
# ensemble-mean latent state, member departures, and the decoder CO2 trajectory.
# Crossed states are diagnostic interventions, not physical climate simulations.
background = {p: states[p]["diffusion"].mean(axis=1, keepdims=True) for p in PERIODS}
fluctuation = {p: states[p]["diffusion"] - background[p] for p in PERIODS}
cube = np.empty((2, 2, 2))
crossed = {}
rows = []
for ib, iv, ic in product(range(2), repeat=3):
    b, v, c = [list(PERIODS)[i] for i in (ib, iv, ic)]
    label = f"background_{b}__fluctuations_{v}__co2_{c}"
    path = OUTPUT / f"{label}.npz"
    started = perf_counter()
    if path.exists():
        values = np.load(path)["nino34"]
    else:
        values = decoder(background[b] + fluctuation[v], dates[b], ppm[c])[..., nino]
        np.savez_compressed(path, nino34=values)
    if ib == iv == ic:
        np.testing.assert_allclose(values, existing[b], rtol=1e-5, atol=5e-4)
    residual = ensemble_index(values)
    cube[ib, iv, ic] = residual.var(axis=0).mean()
    index = xr.DataArray(
        residual.T, dims=("member", "time"), coords=dict(time=dates[b])
    )
    acf = lag_autocorrelation(index, max_lag=24, detrend="none")
    crossed[label] = residual
    rows.append(
        dict(
            background=b,
            fluctuations=v,
            decoder_co2=c,
            std_degC=float(residual.std(axis=0).mean()),
            variance_degC2=float(cube[ib, iv, ic]),
            std_member_min=float(residual.std(axis=0).min()),
            std_member_max=float(residual.std(axis=0).max()),
            acf12=float(acf.sel(lag_months=12).mean()),
        )
    )
    print(
        f"{label}: SD {rows[-1]['std_degC']:.3f} °C; ACF12 {rows[-1]['acf12']:.3f}; {perf_counter()-started:.1f}s",
        flush=True,
    )
pd.DataFrame(rows).to_csv(OUTPUT / "decoder_factorial.csv", index=False)
contributions = log_variance_contributions(cube)
pd.DataFrame(
    dict(
        factor=["latent background", "latent fluctuations", "decoder CO2"],
        log_variance_change=contributions,
        variance_multiplier=np.exp(contributions),
    )
).to_csv(OUTPUT / "factorial_contributions.csv", index=False)

# A complementary local test: the SAME historical ENSO-associated perturbation
# around actual AE and generated states, under either CO2 input. This distinguishes
# changing decoder gain from changes in the fluctuation pattern itself.
direction = fit_enso_direction(
    cache["training"].numpy(), train_y, train_time.month, train_ppm
)
np.save(OUTPUT / "historical_enso_direction.npy", direction)
positions = np.concatenate(
    [np.arange(12 * year, 12 * (year + 1)) for year in GAIN_YEARS]
)
gain_rows = []
for period, source, c in product(PERIODS, ("ae", "diffusion"), PERIODS):
    z = states[period][source][positions]
    calendar = pd.DatetimeIndex(dates[period][positions])
    change = direction[calendar.month - 1, None] * PERTURBATION
    positive = decoder(z + change, calendar.values, ppm[c][positions])[..., nino]
    negative = decoder(z - change, calendar.values, ppm[c][positions])[..., nino]
    gain = (positive - negative) / (2 * PERTURBATION)
    for month in range(1, 13):
        subset = gain[calendar.month == month]
        gain_rows.append(
            dict(
                source=source,
                background=period,
                decoder_co2=c,
                month=month,
                mean_gain=float(subset.mean()),
                rms_gain=float(np.sqrt(np.mean(subset**2))),
            )
        )
    print(
        f"ENSO-direction decoder gain: {source}/{period}/{c} CO2: {gain.mean():.3f}",
        flush=True,
    )
pd.DataFrame(gain_rows).to_csv(OUTPUT / "decoder_directional_gain.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
vmax = np.sqrt(cube).max()
for i, name in enumerate(PERIODS):
    values = np.sqrt(cube[:, :, i])
    axes[i].imshow(values, vmin=0, vmax=vmax, cmap="YlGnBu")
    axes[i].set_xticks([0, 1], ["Historical", "Future"])
    axes[i].set_yticks([0, 1], ["Historical", "Future"])
    axes[i].set_xlabel("Latent fluctuations")
    axes[i].set_ylabel("Latent background")
    axes[i].set_title(f"{name.title()} decoder CO₂")
    for (row, col), value in np.ndenumerate(values):
        axes[i].text(
            col,
            row,
            f"{value:.2f} °C",
            ha="center",
            va="center",
            color="white" if value > 0.6 * vmax else "black",
            fontsize=15,
        )
gain = (
    pd.DataFrame(gain_rows)
    .groupby(["source", "background", "decoder_co2"])
    .mean(numeric_only=True)
)
for source, color in (("ae", "#22834c"), ("diffusion", "#327bc3")):
    for period, style in (("historical", "-"), ("future", "--")):
        values = [gain.loc[(source, period, c), "mean_gain"] for c in PERIODS]
        axes[2].plot(
            [0, 1],
            values,
            style,
            color=color,
            marker="o",
            label=f"{'AE' if source=='ae' else 'DiT'} {period} states",
        )
axes[2].set_xticks([0, 1], ["Historical CO₂", "Future CO₂"])
axes[2].set_ylabel("Decoder gain along historical ENSO direction")
axes[2].set_title("Same latent perturbation, different contexts")
axes[2].legend(fontsize=8, frameon=False)
axes[2].grid(alpha=0.2)
fig.suptitle(
    "Niño-3.4: latent fluctuations versus decoder sensitivity\nHeatmaps: pooled member variance → SD; exact ensemble mean removed",
    fontsize=12,
)
fig.savefig(OUTPUT / "decoder_variance_controls.png", dpi=190)
fig.savefig(OUTPUT / "decoder_variance_controls.pdf")
plt.close(fig)
summary = dict(
    interpretation="Counterfactual decoder sensitivity on saved states; not a causal attribution of training or an autonomous control rollout",
    primary_baseline="Deterministic VAE posterior-mean reconstruction",
    crop_max_error_degC=decoder.crop_max_error,
    historical_co2_mean=float(ppm["historical"].mean()),
    future_co2_mean=float(ppm["future"].mean()),
    log_variance_contributions=dict(
        zip(["background", "fluctuations", "co2"], contributions.tolist())
    ),
    historical_variance=float(cube[0, 0, 0]),
    future_variance=float(cube[1, 1, 1]),
)
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
forcing.close()
lock.close()
print(f"Finished diagnostic: {OUTPUT}", flush=True)
