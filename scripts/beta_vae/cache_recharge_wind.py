"""Add monthly zonal wind stress to the existing climate-mode field caches.

Only the atmosphere decoder is evaluated. Existing forecasts, weights, and
climate-mode caches are read without modification.
"""

import sys
import json
import logging
import fcntl
from pathlib import Path
import numpy as np
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.loading import load_models
from monthly_diffusion.checkpoints import load_checkpoint, file_digest, model_identity
from workflows.data.run_data import load_run_co2
from workflows.analysis.climate_modes import coarse_field
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.long_rollout import save_dataset

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
PREVIOUS = RUN / "analysis/climate_modes"
OUTPUT = RUN / "analysis/recharge_variance"
YEARS = list(range(1966, 1996)) + list(range(2071, 2101))
ARCHIVES = {
    "diffusion": RUN / "ar_latents_1966_2100_31nfe",
    "constant": RUN / "ar_latents_constant_co2_1966_2100_31nfe",
}
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available() else "cpu"
)
torch.set_num_threads(2)
logging.basicConfig(level=logging.WARNING)
OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / "wind_cache.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
previous = json.loads((PREVIOUS / "cache_identity.json").read_text())
if model_identity(RUN, diffusion=True) != previous["models"]:
    raise ValueError("Changed models since original climate-mode cache")
references = [Path(item["path"]) for item in previous["reference_files"]]
for path, item in zip(references, previous["reference_files"]):
    if (
        path.stat().st_size != item["size"]
        or path.stat().st_mtime_ns != item["mtime_ns"]
    ):
        raise ValueError(f"Changed reference: {path}")
constant_ppm = json.loads((ARCHIVES["constant"] / "identity.json").read_text())[
    "constant_co2_ppm"
]
guard_cache(
    OUTPUT / "wind_identity.json",
    dict(
        version=1,
        previous_cache_sha256=file_digest(PREVIOUS / "cache_identity.json"),
        years=YEARS,
        variable="tau_x",
        factor=5,
        validity_sha256=file_digest(AE_RUN / "analysis/ae/tau_x_maps.nc"),
        forcing_sha256=file_digest(
            Path(json.loads((AE_RUN / "run.json").read_text())["source"]["co2_netcdf"])
        ),
        decoder_constant_ppm=constant_ppm,
    ),
)
identity = file_digest(OUTPUT / "wind_identity.json")
fitted = load_checkpoint(AE_RUN / "atmosphere/setup.pt")["preprocessor"].stats["tau_x"]
with xr.open_dataset(references[0]) as first:
    mask = xr.DataArray(
        np.asarray(fitted.get("data_mask", fitted["mask"]), dtype=bool),
        dims=("lat", "lon"),
        coords=dict(lat=first.lat.load(), lon=first.lon.load()),
    )
with xr.open_dataset(AE_RUN / "analysis/ae/t2m_series.nc") as series:
    months = series.sizes["time"]
with xr.open_dataset(AE_RUN / "analysis/ae/tau_x_maps.nc") as maps:
    mask = mask & (maps.valid_months.load() == months)
_, area = coarse_field(xr.zeros_like(mask, dtype=float), mask)
save_dataset(
    area.rename("tau_x").to_dataset().assign_attrs(identity_sha256=identity),
    OUTPUT / "wind_area.nc",
)
forcing, model = load_run_co2(AE_RUN), None
for source in ("reference", "ae", "diffusion", "constant"):
    handles = (
        [xr.open_dataset(path) for path in references] if source == "reference" else []
    )
    for year in YEARS:
        destination = OUTPUT / "wind_cache" / source / f"{year}.nc"
        archive = ARCHIVES.get(source)
        latent_path = archive / f"year-{year}.pt" if archive else None
        digest = file_digest(latent_path) if latent_path else "not_applicable"
        if destination.exists():
            with xr.open_dataset(destination) as cached:
                if (
                    cached.attrs.get("identity_sha256") != identity
                    or cached.attrs.get("latent_sha256") != digest
                ):
                    raise ValueError(f"Stale cache {destination}")
            continue
        if source == "reference":
            pieces = []
            for member, handle in enumerate(handles):
                field = handle.tau_x.sel(time=str(year)).load().astype(float)
                coarse, _ = coarse_field(field, mask)
                pieces.append(coarse.expand_dims(member=[member]))
            wind = xr.concat(pieces, dim="member", join="exact")
        elif source == "ae":
            with xr.open_zarr(AE_RUN / f"ae_reconstruction/year-{year}.zarr") as handle:
                field = handle.tau_x.load().astype(float)
            wind, _ = coarse_field(field, mask)
            wind = wind.expand_dims(member=[0])
        else:
            if model is None:
                model = load_models(RUN, device=DEVICE, diffusion=False, batch_size=4)
            saved = load_checkpoint(latent_path)
            if saved["identity_sha256"] != file_digest(archive / "identity.json"):
                raise ValueError("Changed latent archive")
            with torch.inference_mode():
                fields, _ = model.decode(
                    saved["atmosphere"],
                    co2=constant_ppm if source == "constant" else forcing,
                )
            wind, _ = coarse_field(
                fields.tau_x.reset_coords(drop=True).astype(float), mask
            )
            del fields, saved
        wind = wind.assign_coords(
            time=np.array(
                [f"{year}-{month:02d}-01" for month in range(1, 13)],
                dtype="datetime64[ns]",
            )
        )
        ds = wind.astype("float32").rename("tau_x").to_dataset()
        ds.attrs.update(identity_sha256=identity, latent_sha256=digest)
        save_dataset(ds, destination)
        if year % 5 == 0 or year in (1966, 2071):
            print(f"{source}: wind stress through {year}; {DEVICE}", flush=True)
    for handle in handles:
        handle.close()
print(f"Finished wind cache: {OUTPUT}", flush=True)
