"""Decode existing VAE rollouts once; retain compact monthly fields and indices.

No forecasting or training. Annual resumable caches cover the historical and
future evaluation windows plus the reference-only PDO training interval.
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
from workflows.analysis.climate_modes import compact_physical_fields, coarse_field
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.diffusion_comparison import check_diffusion_runs

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
OUTPUT = RUN / "analysis/climate_modes"
VARIABLES = ["sst", "t2m", "mtpr", "d20", "ohc300", "mslp", "u50"]
YEARS = list(range(1966, 2007)) + list(range(2071, 2101))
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
logging.getLogger("fontTools").setLevel(logging.WARNING)

OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / "cache.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
check_diffusion_runs(AE_RUN, {"diffusion": RUN})
record = json.loads(
    (
        AE_RUN / "analysis/ae/enso_ensemble_mean/reference_ensemble_raw_sst_boxes.json"
    ).read_text()
)
references = [Path(entry["path"]) for entry in record["files"]]
support_path = AE_RUN / "analysis/ae/enso/sst_support.nc"
constant_record = json.loads((ARCHIVES["constant"] / "identity.json").read_text())
constant_ppm = constant_record["constant_co2_ppm"]
models = model_identity(RUN, diffusion=True)
for name, archive in ARCHIVES.items():
    saved_identity = json.loads((archive / "identity.json").read_text())
    if saved_identity["models"] != models:
        raise ValueError(f"Model weights changed since {name} rollout")
guard_cache(
    OUTPUT / "cache_identity.json",
    dict(
        version=1,
        models=models,
        reference_files=[
            dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
            for p in references
        ],
        reconstruction=file_digest(AE_RUN / "ae_reconstruction/reconstruction.json"),
        ae_analysis=file_digest(AE_RUN / "analysis/ae/identity.json"),
        enso_support=file_digest(support_path),
        archives={k: file_digest(v / "identity.json") for k, v in ARCHIVES.items()},
        variables=VARIABLES,
        years=YEARS,
        coarse_factor=5,
        decoder_forcing={
            "diffusion": "original prescribed SSP3-7.0",
            "constant": constant_ppm,
        },
        support="Fixed native r1 all-period reference/AE support; a coarse cell is missing if ANY supported native pixel is missing; analysis uses common complete coarse support",
    ),
)
identity = file_digest(OUTPUT / "cache_identity.json")
enso_support = xr.load_dataset(support_path).sst_support.astype(bool)
stats = {}
for component in ("atmosphere", "ocean"):
    stats.update(load_checkpoint(AE_RUN / component / "setup.pt")["preprocessor"].stats)
with xr.open_dataset(references[0]) as first:
    coords = dict(lat=first.lat.load(), lon=first.lon.load())
with xr.open_dataset(AE_RUN / "analysis/ae/t2m_series.nc") as series:
    months = series.sizes["time"]
masks, areas = {}, {}
for variable in VARIABLES:
    fitted = stats[variable]
    mask = xr.DataArray(
        np.asarray(fitted.get("data_mask", fitted["mask"]), dtype=bool),
        dims=("lat", "lon"),
        coords=coords,
    )
    with xr.open_dataset(AE_RUN / f"analysis/ae/{variable}_maps.nc") as maps:
        masks[variable] = mask & (maps.valid_months.load() == months)
    _, areas[variable] = coarse_field(xr.zeros_like(mask, dtype=float), masks[variable])
save_dataset(
    xr.Dataset(areas).assign_attrs(identity_sha256=identity), OUTPUT / "areas.nc"
)
forcing = load_run_co2(AE_RUN)
model = None
for source in ("reference", "ae", "diffusion", "constant"):
    handles = (
        [xr.open_dataset(path) for path in references] if source == "reference" else []
    )
    print(f"Caching {source}; device {DEVICE}", flush=True)
    for year in YEARS:
        path = OUTPUT / "monthly_cache" / source / f"{year}.nc"
        latent_path = (
            ARCHIVES[source] / f"year-{year}.pt" if source in ARCHIVES else None
        )
        latent_digest = file_digest(latent_path) if latent_path else "not_applicable"
        if path.exists():
            with xr.open_dataset(path) as cached:
                if (
                    cached.attrs.get("identity_sha256") != identity
                    or cached.attrs.get("latent_sha256") != latent_digest
                ):
                    raise ValueError(f"Stale cache: {path}")
            continue
        if source == "reference":
            pieces = []
            for member, handle in enumerate(handles):
                fields = (
                    handle[VARIABLES]
                    .sel(time=str(year))
                    .load()
                    .expand_dims(member=[member])
                )
                pieces.append(
                    compact_physical_fields(fields, masks, enso_support, VARIABLES)
                )
            compact = xr.concat(pieces, dim="member", join="exact")
            del pieces, fields
        elif source == "ae":
            with xr.open_zarr(AE_RUN / f"ae_reconstruction/year-{year}.zarr") as handle:
                fields = handle[VARIABLES].load()
            compact = compact_physical_fields(fields, masks, enso_support, VARIABLES)
            del fields
        else:
            if model is None:
                model = load_models(RUN, device=DEVICE, diffusion=False, batch_size=4)
            saved = load_checkpoint(latent_path)
            if saved["identity_sha256"] != file_digest(
                ARCHIVES[source] / "identity.json"
            ):
                raise ValueError("Changed latent archive")
            with torch.inference_mode():
                fields = xr.merge(
                    model.decode(
                        saved["atmosphere"],
                        saved["ocean"],
                        co2=constant_ppm if source == "constant" else forcing,
                    )
                )
            compact = compact_physical_fields(
                fields[VARIABLES].reset_coords(drop=True),
                masks,
                enso_support,
                VARIABLES,
            )
            del saved, fields
        if compact.sizes["time"] != 12:
            raise ValueError("Incomplete annual cache")
        compact.attrs.update(
            identity_sha256=identity, latent_sha256=latent_digest, source=source
        )
        save_dataset(compact, path)
        if year % 5 == 0 or year in (1966, 2071):
            print(f"{source}: compact monthly maps through {year}", flush=True)
    for handle in handles:
        handle.close()
print(f"Finished: {OUTPUT}", flush=True)
