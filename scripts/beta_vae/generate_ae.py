"""Reconstruct 1850–2100 with selected VAE posterior means and actual CO2."""

import sys
import fcntl
from time import perf_counter
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.loading import load_models
from workflows.data.run_data import load_run_data
from workflows.data.dataloader import validate_months, co2_values
from workflows.inference.storage import link_archive
from workflows.inference.reconstruction import (
    reconstruction_metadata,
    prepare_reconstruction_archive,
    completed_year,
    write_reconstruction_year,
)

RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
OUTPUT = RUN / "ae_reconstruction"
VOLUME = Path("/Volumes/Arcos")
ARCHIVE = VOLUME / "monthly-diffusion-production/runs" / RUN.name / "ae_reconstruction"
START, END = "1850-01", "2100-12"
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available() else "cpu"
)
BATCH_SIZE = 4
torch.set_num_threads(4)
if not VOLUME.is_mount():
    raise FileNotFoundError("Mount Arcos before generating the physical archives")
link_archive(OUTPUT, ARCHIVE)
# A second invocation must not write the same annual shard concurrently.
lock = (OUTPUT / "reconstruction.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
print(f"Reconstructing selected VAE posterior means on {DEVICE}: {RUN}", flush=True)
model = load_models(RUN, device=DEVICE, diffusion=False, batch_size=BATCH_SIZE)
assert model.autoencoder.atmosphere.encoder.variational
assert model.autoencoder.ocean.encoder.variational
atmosphere, ocean, _, forcing = load_run_data(RUN)
atmosphere = atmosphere[model.names["atmosphere"]].sel(time=slice(START, END))
ocean = ocean[model.names["ocean"]].sel(time=slice(START, END))
model._validate_pair(atmosphere, ocean)
validate_months(atmosphere.time)
if (
    str(atmosphere.time.values[0])[:7] != START
    or str(atmosphere.time.values[-1])[:7] != END
):
    raise ValueError("Reference data do not cover the requested period")
metadata = reconstruction_metadata(RUN, model, atmosphere, forcing)
prepare_reconstruction_archive(OUTPUT, metadata, resume=True)
started, generated_years = perf_counter(), 0
for year in np.unique(atmosphere.time.dt.year.values):
    a, o = atmosphere.sel(time=str(year)), ocean.sel(time=str(year))
    path = OUTPUT / f"year-{year:04d}.zarr"
    if completed_year(path, a.time):
        print(f"Keeping AE reconstruction {year}", flush=True)
        continue
    latents = model.encode(a, o, co2=forcing)
    fields = model.decode(*latents, co2=forcing)
    write_reconstruction_year(fields, latents, path, co2=co2_values(forcing, a.time))
    generated_years += 1
    seconds = (perf_counter() - started) / generated_years
    remaining = (int(END[:4]) - int(year)) * seconds / 60
    print(
        f"Saved AE reconstruction {year} | {seconds:.1f} s/year | {remaining:.1f} min remaining",
        flush=True,
    )
atmosphere.close()
ocean.close()
forcing.close()
lock.close()
