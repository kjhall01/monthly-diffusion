"""135-year autonomous control at training-mean CO2, with paired terminal noise.

Reuse the original mean-only rollout's exact observed histories and RNG state.
Only transition CO2 changes. Save annual latents and exact restart states.
"""

import sys
import json
import logging
import fcntl
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.loading import load_models
from monthly_diffusion.checkpoints import (
    atomic_save,
    load_checkpoint,
    load_latents,
    file_digest,
    model_identity,
)
from monthly_diffusion.rollout import Forecast, co2_values
from workflows.data.run_data import load_run_co2
from workflows.analysis.diffusion_comparison import check_diffusion_runs
from workflows.analysis.latent_memory import load_noise_calibration
from workflows.analysis.model_comparison import guard_cache

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
ORIGINAL = RUN / "ar_latents_1966_2100_31nfe"
OUTPUT = RUN / "ar_latents_constant_co2_1966_2100_31nfe"
FIRST_YEAR, LAST_YEAR = 1966, 2100
MEMBERS, SEED = 3, 20261123
THREADS, BATCH_SIZE = 4, 4
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(THREADS)
logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(message)s")
selected = check_diffusion_runs(AE_RUN, {"diffusion": RUN})["diffusion"]
original = json.loads((ORIGINAL / "identity.json").read_text())
if (
    original["models"] != model_identity(RUN, diffusion=True)
    or original["members"] != MEMBERS
    or original["seed"] != SEED
    or original["years"] != [FIRST_YEAR, LAST_YEAR]
):
    raise ValueError("Original archive does not match the intended comparison")
if original["device"] != DEVICE:
    raise RuntimeError(
        f"Exact paired noise requires the original {original['device']} device; current device is {DEVICE}"
    )
timesteps = tuple(original["sampler_timesteps"])
if len(timesteps) != 31:
    raise ValueError("Require the same 31-NFE sampler as the completed rollout")
parameters = selected["parameters"]
if (
    not parameters.get("condition_on_co2")
    or parameters.get("co2_transform") != "log_ratio"
    or tuple(parameters[k] for k in ("atmosphere_tau", "ocean_tau"))
    != load_noise_calibration(AE_RUN)
):
    raise ValueError("Transition conditioning/noise calibration differs")
forcing = load_run_co2(AE_RUN)
training_time = load_latents(AE_RUN, "ocean")["training_time"]
training_ppm = co2_values(forcing, training_time).values
CONSTANT_CO2_PPM = float(training_ppm.mean())
if not float(training_ppm.min()) < CONSTANT_CO2_PPM < float(training_ppm.max()):
    raise ValueError("Constant forcing must lie inside the training range")
initial = load_checkpoint(ORIGINAL / "initial_state.pt")
if initial["step"] != 0 or any(n is not None for n in initial["noise"]):
    raise ValueError("Require the original observed initial state")
if not (ORIGINAL / f"year-{LAST_YEAR}.pt").exists():
    raise FileNotFoundError("The comparison rollout must cover the full control length")
OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / "rollout.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
guard_cache(
    OUTPUT / "identity.json",
    dict(
        models=model_identity(RUN, diffusion=True),
        original_archive_sha256=file_digest(ORIGINAL / "identity.json"),
        original_initial_state_sha256=file_digest(ORIGINAL / "initial_state.pt"),
        forcing_sha256=original["forcing_sha256"],
        constant_co2_ppm=CONSTANT_CO2_PPM,
        constant_co2_definition="Arithmetic mean of observed 1966-2006 training ppm",
        training_co2_range=[float(training_ppm.min()), float(training_ppm.max())],
        years=[FIRST_YEAR, LAST_YEAR],
        members=MEMBERS,
        seed=SEED,
        device=DEVICE,
        sampler_timesteps=timesteps,
        batch_size=BATCH_SIZE,
        noise="Same saved initial RNG; require bit-identical terminal-noise tensors every month",
        initialization="Original November/December 1965 posterior means; not re-encoded at constant CO2",
        output="Autonomous latents only; no decoder in the time-stepping loop",
    ),
)
identity = file_digest(OUTPUT / "identity.json")
initial_path = OUTPUT / "initial_state.pt"
if initial_path.exists():
    saved = load_checkpoint(initial_path)
    for actual, expected in zip(saved["history"], initial["history"]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
else:
    atomic_save(initial, initial_path)
paths = sorted(OUTPUT.glob("year-*.pt"))
if [p.name for p in paths] != [
    f"year-{y}.pt" for y in range(FIRST_YEAR, FIRST_YEAR + len(paths))
]:
    raise ValueError("Control archive has missing years")
state = load_checkpoint(initial_path)
if paths:
    last = load_checkpoint(paths[-1])
    if last["identity_sha256"] != identity:
        raise ValueError("Control restart belongs to different settings")
    state = last["restart"]
if state["step"] != len(paths) * 12 or len(paths) > LAST_YEAR - FIRST_YEAR + 1:
    raise ValueError("Control restart chronology differs")
print(
    f"Constant transition CO2: {CONSTANT_CO2_PPM:.6f} ppm; training range {training_ppm.min():.3f}–{training_ppm.max():.3f} ppm",
    flush=True,
)
print(
    f"Selected transition epoch {selected['epoch']}; three members; 31 NFE; resume month {state['step']}",
    flush=True,
)
if len(paths) < LAST_YEAR - FIRST_YEAR + 1:
    model = load_models(RUN, device=DEVICE, batch_size=BATCH_SIZE)
    model.transition.sampler_timesteps = timesteps
    forecast = Forecast(
        model, None, None, co2=CONSTANT_CO2_PPM, members=MEMBERS, seed=SEED, state=state
    )
    started, first_step = perf_counter(), forecast.step
    for year in range(FIRST_YEAR + len(paths), LAST_YEAR + 1):
        samples, noises = [], []
        for _ in range(12):
            samples.append(next(forecast))
            if not all(torch.isfinite(h).all() for h in forecast.history):
                raise FloatingPointError(f"Nonfinite control latent in {year}")
            noises.append(torch.stack([n.detach().cpu() for n in forecast.noise]))
        noise = torch.stack(noises)
        paired = load_checkpoint(ORIGINAL / f"year-{year}.pt")
        torch.testing.assert_close(noise, paired["noise"], rtol=0, atol=0)
        a, o = [xr.concat([pair[i] for pair in samples], "time") for i in (0, 1)]
        times = pd.date_range(f"{year}-01", periods=12, freq="MS")
        for z in (a, o):
            actual = np.array(
                [str(t)[:10] for t in z.time.values], dtype="datetime64[ns]"
            )
            np.testing.assert_array_equal(actual, times.values)
            z.coords["time"] = times
        atomic_save(
            dict(
                atmosphere=a,
                ocean=o,
                noise=noise,
                restart=forecast.state_dict(),
                identity_sha256=identity,
                paired_noise_verified=True,
                paired_year_sha256=file_digest(ORIGINAL / f"year-{year}.pt"),
            ),
            OUTPUT / f"year-{year}.pt",
        )
        seconds = (perf_counter() - started) / (forecast.step - first_step)
        if year % 5 == 0 or year in (FIRST_YEAR, LAST_YEAR):
            print(
                f"Constant CO2: {year} | {seconds:.3f} s/month | {(LAST_YEAR-year)*12*seconds/60:.1f} min remaining | noise exactly paired",
                flush=True,
            )
    del forecast, model
    if DEVICE == "mps":
        torch.mps.empty_cache()
forcing.close()
lock.close()
print(f"Completed constant-CO2 latent archive: {OUTPUT}", flush=True)
