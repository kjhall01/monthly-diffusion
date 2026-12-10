"""Autonomous rollout from any member and month, with exact latent restarts.

Edit the choices below. Initial observations are encoded with their observed
CO2. CONSTANT_CO2_PPM changes only the subsequent transition/decoder forcing.
The archive holds latents, terminal noise and complete RNG/history state.
"""

import fcntl
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import (
    atomic_save,
    file_digest,
    load_checkpoint,
    model_identity,
)
from monthly_diffusion.loading import load_models
from monthly_diffusion.rollout import Forecast, co2_values
from workflows.data.run_data import load_run_co2, reference_path
from workflows.data.sources import open_state_dataset, open_co2
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.transition_ablation import refined_timesteps

RUN = ROOT / "runs/vae_enso/transition_factorized_2blocks"
OUTPUT = RUN / "rollouts/control_1966_seed20261123"
INITIAL_DATA = None  # None: training member; or Path to another canonical member
FORCING_FILE = None  # None: run's forcing file; or Path to another ppm trajectory
FIRST_MONTH = "1966-01"  # first prediction; requires the preceding TWO observations
MONTHS = 1620
MEMBERS = 3
SEED = 20261123
CONSTANT_CO2_PPM = 348.040157969405  # None uses the run's prescribed forcing
SAMPLER_TIMESTEPS = tuple(refined_timesteps(5).tolist())  # 31 evaluations
DECODE = False  # optional native-grid monthly physical output beside each latent chunk
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
BATCH_SIZE = 4
THREADS = 4

torch.set_num_threads(THREADS)
if min(MONTHS, MEMBERS, BATCH_SIZE) < 1:
    raise ValueError("Month, member and batch counts must be positive")
if CONSTANT_CO2_PPM is not None and (
    not np.isfinite(CONSTANT_CO2_PPM) or CONSTANT_CO2_PPM <= 0
):
    raise ValueError("Constant CO2 must be positive finite ppm, or None")
data_path = Path(INITIAL_DATA if INITIAL_DATA is not None else reference_path(RUN))
dates = pd.date_range(FIRST_MONTH, periods=MONTHS, freq="MS")
initial_dates = pd.date_range(
    end=dates[0] - pd.offsets.MonthBegin(), periods=2, freq="MS"
)
forcing_path = Path(
    FORCING_FILE
    if FORCING_FILE is not None
    else json.loads((RUN / "run.json").read_text())["source"]["co2_netcdf"]
)
forcing = open_co2(forcing_path)
rollout_forcing = forcing if CONSTANT_CO2_PPM is None else float(CONSTANT_CO2_PPM)
co2_values(forcing, xr.DataArray(initial_dates, dims="time"))
co2_values(rollout_forcing, xr.DataArray(dates, dims="time"))
OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / "rollout.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
stat = data_path.stat()
guard_cache(
    OUTPUT / "identity.json",
    dict(
        models=model_identity(RUN, diffusion=True),
        initial_source=dict(
            path=str(data_path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns
        ),
        initial_months=initial_dates.strftime("%Y-%m").tolist(),
        first_month=FIRST_MONTH,
        months=MONTHS,
        members=MEMBERS,
        seed=SEED,
        constant_co2_ppm=CONSTANT_CO2_PPM,
        sampler_timesteps=list(SAMPLER_TIMESTEPS),
        forcing_sha256=file_digest(forcing_path),
        device=DEVICE,
        decode=DECODE,
        batch_size=BATCH_SIZE,
    ),
)
identity = file_digest(OUTPUT / "identity.json")
paths = sorted(OUTPUT.glob("chunk-*.pt"))
if [p.name for p in paths] != [f"chunk-{i:05d}.pt" for i in range(len(paths))]:
    raise ValueError("Rollout has a missing chunk")
model = load_models(RUN, device=DEVICE, batch_size=BATCH_SIZE)
model.transition.sampler_timesteps = SAMPLER_TIMESTEPS
initial_path = OUTPUT / "initial_state.pt"
if not initial_path.exists():
    if paths:
        raise ValueError("Saved rollout is missing its original initial state")
    with open_state_dataset(data_path) as source:
        selected = source.sel(time=initial_dates)
        atmosphere = selected[model.names["atmosphere"]].load()
        ocean = selected[model.names["ocean"]].load()
    forecast = Forecast(
        model, atmosphere, ocean, co2=forcing, members=MEMBERS, seed=SEED
    )
    atomic_save(forecast.state_dict(), initial_path)
state = load_checkpoint(initial_path)
if paths:
    previous = load_checkpoint(paths[-1])
    if previous["identity_sha256"] != identity:
        raise ValueError("Restart belongs to different rollout settings")
    state = previous["restart"]
if state["step"] != min(len(paths) * 12, MONTHS) or len(paths) > (MONTHS + 11) // 12:
    raise ValueError("Saved chunks and restart chronology disagree")
forecast = Forecast(
    model, None, None, co2=rollout_forcing, members=MEMBERS, seed=SEED, state=state
)
for chunk in range(len(paths), (MONTHS + 11) // 12):
    first = forecast.step
    samples, noises = [], []
    for _ in range(min(12, MONTHS - first)):
        samples.append(next(forecast))
        if not all(torch.isfinite(h).all() for h in forecast.history):
            raise FloatingPointError(f"Nonfinite latent at step {forecast.step}")
        noises.append(torch.stack([n.detach().cpu() for n in forecast.noise]))
    latents = [xr.concat([pair[i] for pair in samples], "time") for i in (0, 1)]
    for z in latents:
        actual = np.array([str(t)[:10] for t in z.time.values], dtype="datetime64[ns]")
        np.testing.assert_array_equal(actual, dates[first : forecast.step].values)
        z.coords["time"] = dates[first : forecast.step]
    # Write physical output first so a decode failure cannot leave a completed
    # latent chunk with a silently missing physical counterpart on resume.
    if DECODE:
        fields = xr.merge(model.decode(*latents, co2=rollout_forcing), join="exact")
        pending = OUTPUT / f"physical-{chunk:05d}.partial.nc"
        fields.to_netcdf(pending)
        pending.replace(OUTPUT / f"physical-{chunk:05d}.nc")
    atomic_save(
        dict(
            atmosphere=latents[0],
            ocean=latents[1],
            noise=torch.stack(noises),
            restart=forecast.state_dict(),
            identity_sha256=identity,
        ),
        OUTPUT / f"chunk-{chunk:05d}.pt",
    )
    print(
        f"{dates[forecast.step - 1]:%Y-%m}: {forecast.step}/{MONTHS} months saved",
        flush=True,
    )
forcing.close()
lock.close()
print(f"Rollout complete: {OUTPUT}", flush=True)
