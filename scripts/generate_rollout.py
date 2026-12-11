"""Autonomous rollout from any member and month, with exact latent restarts.

Initial observations are encoded with their observed
CO2. CONSTANT_CO2_PPM changes only the subsequent transition/decoder forcing.
The archive holds latents and forcing. Each boundary retains only the last
terminal noise, two history months, and complete RNG state; no monthly noise archive.
"""

import argparse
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
from monthly_diffusion.checkpoints import read_run
from monthly_diffusion.data import open_state_dataset, open_co2
from _support.identity import guard_cache
from monthly_diffusion.sampler import refined_timesteps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--data", type=Path, help="Canonical member file for the two history observations"
)
parser.add_argument(
    "--co2",
    type=Path,
    help="Observed/trajectory forcing file, including initialization months",
)
parser.add_argument("--start", required=True, help="First prediction month, YYYY-MM")
parser.add_argument("--months", type=int, default=1620)
parser.add_argument("--members", type=int, default=3)
parser.add_argument("--seed", type=int, default=20261123)
parser.add_argument("--constant-co2", type=float)
parser.add_argument("--device", default=None)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument(
    "--batch-size",
    type=int,
    default=4,
    help="Physical initialization/decode batch size",
)
parser.add_argument("--walltime-hours", type=float, default=24.0)
args = parser.parse_args()
from monthly_diffusion.loading import default_device
from _support.time_limit import check_time_limit, TrainingTimeLimit
from time import perf_counter

RUN, OUTPUT = args.run.resolve(), args.output.resolve()
INITIAL_DATA, FORCING_FILE = args.data, args.co2
FIRST_MONTH, MONTHS, MEMBERS = args.start, args.months, args.members
SEED, CONSTANT_CO2_PPM = args.seed, args.constant_co2
DEVICE = str(default_device(args.device))
THREADS, BATCH_SIZE = args.threads, args.batch_size
SAMPLER_TIMESTEPS = tuple(refined_timesteps(5).tolist())
deadline = perf_counter() + args.walltime_hours * 3600

torch.set_num_threads(THREADS)
if min(MONTHS, MEMBERS, BATCH_SIZE) < 1:
    raise ValueError("Month, member and batch counts must be positive")
if CONSTANT_CO2_PPM is not None and (
    not np.isfinite(CONSTANT_CO2_PPM) or CONSTANT_CO2_PPM <= 0
):
    raise ValueError("Constant CO2 must be positive finite ppm, or None")
data_path = Path(
    INITIAL_DATA if INITIAL_DATA is not None else read_run(RUN)["source"]["state_zarr"]
)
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
        batch_size=BATCH_SIZE,
    ),
)
identity = file_digest(OUTPUT / "identity.json")
identity_record = json.loads((OUTPUT / "identity.json").read_text())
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
    samples = []
    try:
        check_time_limit(deadline)
    except TrainingTimeLimit:
        print(
            "Interrupted at a committed chunk. Rerun this command to resume.",
            flush=True,
        )
        raise SystemExit(75)
    for _ in range(min(12, MONTHS - first)):
        samples.append(next(forecast))
        if not all(torch.isfinite(h).all() for h in forecast.history):
            raise FloatingPointError(f"Nonfinite latent at step {forecast.step}")
    latents = [xr.concat([pair[i] for pair in samples], "time") for i in (0, 1)]
    for z in latents:
        actual = np.array([str(t)[:10] for t in z.time.values], dtype="datetime64[ns]")
        np.testing.assert_array_equal(actual, dates[first : forecast.step].values)
        z.coords["time"] = dates[first : forecast.step]
    atomic_save(
        dict(
            atmosphere=latents[0],
            ocean=latents[1],
            co2=co2_values(rollout_forcing, latents[0].time),
            identity=identity_record,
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
