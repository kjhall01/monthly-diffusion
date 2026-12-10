"""Decode the VAE two-block factorized-FiLM archive into compact series and climate maps.

Monthly full-resolution physical fields are held for one year, then discarded.
The exact saved latents can always be decoded again. Reference fields select
evaluation support only; they are never supplied to the autonomous transition.
"""

import sys
import gc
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
from workflows.data.run_data import load_reference_data, load_run_co2
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.long_rollout import save_dataset
from workflows.analysis.dynamics_comparison import matched_global_mean
from workflows.analysis.enso_dynamics import BOXES
from workflows.analysis.indices import regional_mean
from workflows.analysis.diffusion_comparison import check_diffusion_runs

AE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_0.01"
RUN = AE_RUN / "transition_factorized_2blocks"
RUNS = {"diffusion": RUN}
OUTPUT = RUN / "analysis"
SUPPORT = AE_RUN / "analysis/ae/enso/sst_support.nc"
BASELINE = (1966, 2006)
PAST, FUTURE = (1966, 1995), (2071, 2100)
MAP_VARIABLES = [
    "sst",
    "t2m",
    "mtpr",
    "ssh",
    "mld",
    "d20",
    "ohc300",
    "ohc700_minus_ohc300",
    "sic",
    "ssrd",
    "sss",
    "olr",
]
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available() else "cpu"
)
BATCH_SIZE, THREADS = 4, 4

torch.set_num_threads(THREADS)
logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(message)s")
selected = check_diffusion_runs(AE_RUN, RUNS)
OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / "decode.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
guard_cache(
    OUTPUT / "decode_identity.json",
    dict(
        models={
            name: model_identity(run, diffusion=True) for name, run in RUNS.items()
        },
        rollouts={
            name: file_digest(run / "ar_latents_1966_2100_31nfe/identity.json")
            for name, run in RUNS.items()
        },
        reconstruction=file_digest(AE_RUN / "ae_reconstruction/reconstruction.json"),
        ae_analysis=file_digest(AE_RUN / "analysis/ae/identity.json"),
        support=file_digest(SUPPORT),
        periods=[BASELINE, PAST, FUTURE],
        map_variables=MAP_VARIABLES,
        batch_size=BATCH_SIZE,
        global_mean_support="Reference-finite cells each month intersected with fixed AE training mask",
        map_support="Fixed cells valid throughout the completed reference/AE reconstruction",
    ),
)
identity = file_digest(OUTPUT / "decode_identity.json")
support = xr.load_dataset(SUPPORT).sst_support.astype(bool)
atmosphere, ocean, _ = load_reference_data(AE_RUN)
reference = xr.merge((atmosphere, ocean), join="exact")
forcing = load_run_co2(AE_RUN)
stats = {}
for component in ("atmosphere", "ocean"):
    stats.update(load_checkpoint(AE_RUN / component / "setup.pt")["preprocessor"].stats)

masks, map_support, varying_support = {}, {}, set()
with xr.open_dataset(AE_RUN / "analysis/ae/t2m_series.nc") as ds:
    reference_months = len(ds.time)
for variable, fitted in stats.items():
    masks[variable] = xr.DataArray(
        np.asarray(fitted.get("data_mask", fitted["mask"]), dtype=bool),
        dims=("lat", "lon"),
        coords=dict(lat=reference.lat, lon=reference.lon),
    )
    with xr.open_dataset(AE_RUN / f"analysis/ae/{variable}_maps.nc") as ds:
        if variable in MAP_VARIABLES:
            map_support[variable] = (ds.valid_months == reference_months) & masks[
                variable
            ]
        if bool((masks[variable] & (ds.valid_months != reference_months)).any()):
            varying_support.add(variable)
print(
    f"Reading monthly reference validity only for {sorted(varying_support)}", flush=True
)

for label, run in RUNS.items():
    source = run / "ar_latents_1966_2100_31nfe"
    source_identity = file_digest(source / "identity.json")
    model = None
    for year in range(PAST[0], FUTURE[1] + 1):
        spatial = year <= BASELINE[1] or year >= FUTURE[0]
        series_path = OUTPUT / "series_cache" / label / f"{year}.nc"
        maps_path = OUTPUT / "annual_maps" / label / f"{year}.nc"
        latent_path = source / f"year-{year}.pt"
        digest = file_digest(latent_path)
        paths = [series_path] + ([maps_path] if spatial else [])
        pending = []
        for path in paths:
            if path.exists():
                with xr.open_dataset(path) as cached:
                    if (
                        cached.attrs.get("identity_sha256") != identity
                        or cached.attrs.get("latent_sha256") != digest
                    ):
                        raise ValueError(f"Changed decode cache: {path}")
            else:
                pending.append(path)
        if pending:
            if model is None:
                model = load_models(
                    run, device=DEVICE, diffusion=False, batch_size=BATCH_SIZE
                )
            saved = load_checkpoint(latent_path)
            if (
                saved["identity_sha256"] != source_identity
                or saved["restart"]["step"] != (year - PAST[0] + 1) * 12
            ):
                raise ValueError("Changed latent archive")
            fields = xr.merge(
                model.decode(saved["atmosphere"], saved["ocean"], co2=forcing)
            )
            fields = fields.reset_coords(drop=True)
            values = {}
            for variable in fields:
                mask = masks[variable]
                truth = (
                    reference[variable]
                    .sel(time=fields.time)
                    .load()
                    .reset_coords(drop=True)
                    if variable in varying_support
                    else xr.zeros_like(mask, dtype=float).where(mask)
                )
                values[variable] = matched_global_mean(
                    fields[variable].astype("float64"), truth, mask
                )
            tropical = fields.sst.sel(lat=support.lat, lon=support.lon)
            if bool((support & ~np.isfinite(tropical)).any()):
                raise FloatingPointError("Nonfinite SST on the common ENSO support")
            for name, (lat, lon) in BOXES.items():
                values[name] = regional_mean(
                    tropical.where(support).astype("float64"),
                    lat_bounds=lat,
                    lon_bounds=lon,
                )
            for component in ("atmosphere", "ocean"):
                z = saved[component]
                values[component + "_latent_rms"] = np.sqrt(
                    (z**2).mean(("node", "channel"))
                )
            attrs = dict(identity_sha256=identity, latent_sha256=digest)
            save_dataset(xr.Dataset(values).assign_attrs(attrs), series_path)
            if spatial:
                maps = {}
                for variable in MAP_VARIABLES:
                    if bool(
                        (map_support[variable] & ~np.isfinite(fields[variable])).any()
                    ):
                        raise FloatingPointError(
                            f"Nonfinite {variable} on fixed map support"
                        )
                    maps[variable] = (
                        fields[variable]
                        .astype("float64")
                        .mean("time", skipna=False)
                        .where(map_support[variable])
                    )
                save_dataset(xr.Dataset(maps).assign_attrs(attrs), maps_path)
            del fields, saved
        if year % 5 == 0 or year == PAST[0]:
            print(f"Decoded {label} through {year}", flush=True)
    if model is not None:
        del model
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()
forcing.close()
atmosphere.close()
ocean.close()
print(f"Decoded series and spatial summaries: {OUTPUT}", flush=True)
