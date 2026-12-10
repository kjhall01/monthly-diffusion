"""Matched autonomous 1966–2100 trajectories; save latents, noise and restarts.

Three members start from the same cached November/December 1965 observations.
Use actual SSP3-7.0 decoder CO2. The denoiser uses month and diffusion time,
with log-CO2 conditioning. No future reference state is injected.
"""

import sys
import gc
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
    file_digest,
    model_identity,
)
from monthly_diffusion.rollout import Forecast
from workflows.analysis.transition_ablation import refined_timesteps
from workflows.data.run_data import load_run_co2
from workflows.analysis.diffusion_comparison import check_diffusion_runs
from workflows.analysis.latent_memory import load_noise_calibration
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.initialization_controls import (
    check_reconstruction,
    read_ae_latents,
    observed_initial_state,
)

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUNS = {"diffusion": AE_RUN / "transition_factorized_2blocks"}
FIRST_YEAR, LAST_YEAR = 1966, 2100
MEMBERS, SEED = 3, 20261123
SAMPLER_TIMESTEPS = tuple(refined_timesteps(5).tolist())  # 31 evaluations
BATCH_SIZE, THREADS = 4, 4
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(THREADS)
logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(message)s")
selected = check_diffusion_runs(AE_RUN, RUNS)
forcing = load_run_co2(AE_RUN)
check_reconstruction(AE_RUN, forcing)
encoded = read_ae_latents(AE_RUN, FIRST_YEAR - 1)
initial = observed_initial_state(
    encoded, members=MEMBERS, seed=SEED, device=torch.device(DEVICE)
)
for label, run in RUNS.items():
    if not selected[label]["parameters"].get("condition_on_co2", False):
        raise ValueError("Unexpected transition conditioning")
    parameters = selected[label]["parameters"]
    expected_taus = load_noise_calibration(AE_RUN)
    if (
        tuple(parameters[key] for key in ("atmosphere_tau", "ocean_tau"))
        != expected_taus
    ):
        raise ValueError("Rollout must use the calibrated training noise timescales")
    if (
        parameters.get("denoiser") != "factorized_frozen_dit"
        or parameters["depth"] != 2
    ):
        raise ValueError("Expected the two-block factorized FiLM DiT")
    objective_path = run / "diffusion/objective.json"
    objective = json.loads(objective_path.read_text())
    if (
        file_digest(objective_path)
        != selected[label]["training_settings"]["objective_digest"]
        or not objective["match_rollout_noise"]
        or objective["history_months"] != 2
        or objective["rollout_steps"] != 3
    ):
        raise ValueError("Unexpected rollout training/noise objective")
    if parameters.get("co2_transform") != "log_ratio":
        raise ValueError("Expected log(ppm / 280) transition conditioning")
    output = run / "ar_latents_1966_2100_31nfe"
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "rollout.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard_cache(
        output / "identity.json",
        dict(
            models=model_identity(run, diffusion=True),
            ae_reconstruction_sha256=file_digest(
                AE_RUN / "ae_reconstruction/reconstruction.json"
            ),
            initial_latent_year=FIRST_YEAR - 1,
            years=[FIRST_YEAR, LAST_YEAR],
            sampler_timesteps=list(SAMPLER_TIMESTEPS),
            members=MEMBERS,
            seed=SEED,
            forcing_sha256=file_digest(
                Path(json.loads((run / "run.json").read_text())["source"]["co2_netcdf"])
            ),
            device=DEVICE,
            decoder_batch_size=BATCH_SIZE,
            description="Autonomous coupled latent evolution; actual CO2; three independent members; fixed saved initial latents, noise and RNG state",
        ),
    )
    digest = file_digest(output / "identity.json")
    initial_path = output / "initial_state.pt"
    if initial_path.exists():
        saved = load_checkpoint(initial_path)
        for a, b in zip(saved["history"], initial["history"]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    else:
        atomic_save(initial, initial_path)
    paths = sorted(output.glob("year-*.pt"))
    if [p.name for p in paths] != [
        f"year-{y}.pt" for y in range(FIRST_YEAR, FIRST_YEAR + len(paths))
    ]:
        raise ValueError("Missing rollout year")
    state = load_checkpoint(initial_path)
    if paths:
        previous = load_checkpoint(paths[-1])
        if previous["identity_sha256"] != digest:
            raise ValueError("Changed rollout identity")
        state = previous["restart"]
    if state["step"] != 12 * len(paths) or len(paths) > LAST_YEAR - FIRST_YEAR + 1:
        raise ValueError("Restart and saved chronology disagree")
    if len(paths) == LAST_YEAR - FIRST_YEAR + 1:
        print(f"Keeping completed {label} rollout", flush=True)
        lock.close()
        continue
    model = load_models(run, device=DEVICE, batch_size=BATCH_SIZE)
    # Change only this live sampler; preserve the seven-NFE training checkpoint.
    model.transition.sampler_timesteps = SAMPLER_TIMESTEPS
    forecast = Forecast(
        model, None, None, co2=forcing, members=MEMBERS, seed=SEED, state=state
    )
    started, first_step = perf_counter(), forecast.step
    print(
        f"{label}: epoch {selected[label]['epoch']}, validation {selected[label]['score']:.6f}; 31 NFE; resuming month {first_step}",
        flush=True,
    )
    for year in range(FIRST_YEAR + len(paths), LAST_YEAR + 1):
        samples, noises = [], []
        for _ in range(12):
            samples.append(next(forecast))
            if not all(torch.isfinite(h).all() for h in forecast.history):
                raise FloatingPointError(f"Nonfinite latent: {label}/{year}")
            noises.append(torch.stack([n.detach().cpu() for n in forecast.noise]))
        a, o = [xr.concat([pair[i] for pair in samples], "time") for i in (0, 1)]
        expected = pd.date_range(f"{year}-01", periods=12, freq="MS")
        for z in (a, o):
            actual = np.array(
                [str(t)[:10] for t in z.time.values], dtype="datetime64[ns]"
            )
            np.testing.assert_array_equal(actual, expected.values)
            # Standard numpy dates keep the later analysis interoperable.
            z.coords["time"] = expected
        noise = torch.stack(noises)
        atomic_save(
            dict(
                atmosphere=a,
                ocean=o,
                noise=noise,
                restart=forecast.state_dict(),
                identity_sha256=digest,
            ),
            output / f"year-{year}.pt",
        )
        seconds = (perf_counter() - started) / (forecast.step - first_step)
        if year % 5 == 0 or year in (FIRST_YEAR, LAST_YEAR):
            print(
                f"{label}: {year} | {seconds:.3f} s/month | {(LAST_YEAR-year)*12*seconds/60:.1f} min remaining",
                flush=True,
            )
    del forecast, model, samples, a, o
    lock.close()
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()
forcing.close()
print("Autonomous latent rollout complete; exact restart states saved.", flush=True)
