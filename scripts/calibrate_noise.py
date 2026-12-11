"""Calibrate component noise memory from selected, normalized training means."""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.checkpoints import load_latents, file_digest, read_run
from monthly_diffusion.calibration import calibrate_noise
from monthly_diffusion.loading import export_normalizers
from monthly_diffusion.rollout import validate_months
from _support.identity import guard_cache

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, required=True)
args = parser.parse_args()
run = args.run.resolve()
torch.set_num_threads(2)
record = dict(
    source_run=str(run),
    training_period=read_run(run)["training_period"],
    treatment="monthly_and_trend_removed",
    components={},
)
previous_dates = None
for component in ("atmosphere", "ocean"):
    cache = load_latents(run, component)
    dates = cache["training_time"]
    validate_months(dates)
    labels = [
        f"{y:04d}-{m:02d}" for y, m in zip(dates.dt.year.values, dates.dt.month.values)
    ]
    if [labels[0], labels[-1]] != record["training_period"]:
        raise ValueError("Cache dates differ from the recorded training period")
    if previous_dates is not None and not np.array_equal(dates, previous_dates):
        raise ValueError("Atmosphere and ocean training dates differ")
    previous_dates = dates
    rho, tau = calibrate_noise(
        cache["training"].double().numpy(), dates.dt.month.values
    )
    record["components"][component] = dict(
        rho1=rho,
        tau_months=tau,
        model_digest=cache["model_digest"],
        setup_digest=cache["setup_digest"],
        latent_cache_digest=file_digest(run / component / "latents.pt"),
    )
    print(f"{component}: rho1={rho:.9f}, tau={tau:.9f} months", flush=True)
# Calibration is tied to weights, fitted preprocessing and the actual cache.
# It does not remove seasonality or trend from the diffusion training data.
guard_cache(run / "calibration.json", record)
export_normalizers(run)
