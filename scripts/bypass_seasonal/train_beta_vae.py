"""Train atmosphere, then ocean beta-VAEs from the matched bypass AE's epoch zero.

The only architectural change is a diagonal-Gaussian latent variance head.
Loss = sampled reconstruction MSE + BETA * mean KL per latent coordinate.
No dynamics, seasonal alignment, KL warm-up, or hard latent normalization.
Ordinary reconstructions and downstream latent caches use the posterior mean.
All settings and training loops are here. Rerun to resume an interrupted run.
"""

import sys
import gc
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import random
import fcntl
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from monthly_diffusion.autoencoder import Autoencoder
from monthly_diffusion.mesh import (
    make_equiangular_grid_from_xarray,
    build_mesh_hierarchy,
)
from monthly_diffusion.rollout import fixed_rng
from workflows.run_files import check_script_arguments, create_run
from monthly_diffusion.checkpoints import (
    load_latents,
    load_checkpoint,
    file_digest,
    autoencoder_parameters,
)
from workflows.analysis.model_comparison import guard_cache
from workflows.analysis.ocean_ablation import record_initial_weights
from workflows.training.time_limit import TrainingTimeLimit, check_time_limit
from workflows.data.sources import open_state_dataset, static_fields, open_co2
from monthly_diffusion.preprocessing import (
    validate_fields,
    validate_units,
)
from workflows.data.dataloader import ComponentStates
from workflows.training.ema import EMA
from workflows.training.logging import training_logger
from workflows.training.losses import reconstruction_mse, standard_normal_kl
from workflows.training.files import (
    save_autoencoder_setup,
    load_training_progress,
    save_best_weights,
    save_training_progress,
    add_autoencoder_history,
    select_best_weights,
    save_latent_cache,
)

# All experiment choices live here. No settings module or environment overrides.
ROOT = Path(__file__).resolve().parents[2]
BASELINE_RUN = ROOT / "runs/ae_m432_bypass_w32_sic_log_co2_seasonal64"
BETA = 1e-2  # try 1e-2 next; changing beta automatically selects a separate run
RUN_DIR = ROOT / f"runs/ae_m432_bypass_w32_sic_log_co2_seasonal64_beta_vae_{BETA:g}"
ATMOSPHERE_MASK_POLICY = "support"  # required for the unnormalized bypass
OCEAN_MASK_POLICY = "support"
TIME_LIMIT_HOURS = 4.0
DATA = Path(
    "/Users/kyle/Dev/monthly-diffusion-data/data/e3smv2-five-member-1850-2100/regular_latlon_1deg/e3smv2_monthly_1deg_r1i1p1f1_185001-210012.nc"
)
CO2 = Path(
    "/Users/kyle/Dev/monthly-diffusion-data/data/co2-forcing-v1/products/co2_monthly_e3sm_ssp370_185001-210012.nc"
)
TRAIN_PERIOD = slice("1966-01", "2006-12")
VALIDATION_PERIOD = slice("1958-01", "1965-12")
ATMOSPHERE_VARIABLES = [
    "sfcWind",
    "t2m",
    "tcwv",
    "mtpr",
    "mslp",
    "olr",
    "z500",
    "tau300_700",
    "t850",
    "t500",
    "u200",
    "v200",
    "u50",
    "ssrd",
    "tau_x",
    "tau_y",
]
OCEAN_VARIABLES = [
    "sst",
    "ssh",
    "sss",
    "mld",
    "sic",
    "d20",
    "ohc300",
    "ohc700_minus_ohc300",
]
# The original fitted preprocessing contains these frozen transforms/scales:
#   inverse-softplus: sfcWind / 5, tcwv / 10, mtpr / 1e-5, ssrd / 100,
#                    mld / 5 and d20 / 50 (in their source units).
#   SIC: logit, clipped to [1e-4, 1-1e-4]. All other variables: identity.
# SIC is the only sea-ice variable; all eight ocean variables have equal weight.
CENTERING = "annual_zonal"  # training mean over time and longitude, per latitude
# Its scales are unweighted scalar stds after zonal centering. Finite constant
# ice cells are retained; actual missing-data masks are separate per variable.

WIDTH = 32
FILM_HIDDEN_WIDTH = 32  # geography branch
FILM_MONTH_WIDTH = 64
FILM_MONTH_DEPTH = 7  # hidden layers, not counting the output affine map
FILM_CO2_WIDTH = 64
FILM_CO2_DEPTH = 2
LATENT_CHANNELS = 4
MESH_LEVELS = (4, 3, 2)
REFINERS = (6, 6, 4)  # per mesh in BOTH encoder and decoder
REFINER_MLP_RATIO = 0  # frozen used ECC-only refiners
ENCODER_FULL_PATH_FILM = False  # leave same-mesh residual skips raw
TRANSFER_BYPASS = True  # raw mean-pooling down and interpolation up
CONDITION_TRANSFERS = True
RESIDUAL_FILM_ONLY = True
# Transfers: fixed_transfer(h) + learned_transfer(FiLM(h)).
# Refiners retain raw skips; the decoder also retains the raw output path.
ROTATION = (17, 23, 11)
CONDITION_ON_CO2 = True
CO2_TRANSFORM = "log_ratio"  # exactly natural log(ppm / 280); no standardization
CO2_REFERENCE_PPM = 280.0
# Factorized FiLM: local statics + annual sin/cos, with CO2 added after SiLU.
# Share the per-level conditioning weights between encoder and decoder as before.
# More conditioning capacity does not itself impose seasonal invariance on latents.

BATCH_SIZE = 4
EPOCHS = 1000
PATIENCE = 5
MIN_DELTA = 1e-4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
OPTIMIZER_EPS = 1e-6
EMA_DECAY = 0.995  # validate/select the smoothed weights, as in previous runs
SEED = 20260716
VALIDATION_SEED = 271828
RESUME = True
LOAD_IN_MEMORY = True  # one component at a time
THREADS = 4
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)

check_script_arguments()
if not np.isfinite(BETA) or BETA <= 0:
    raise ValueError("BETA must be finite and positive")
if min(BATCH_SIZE, EPOCHS, PATIENCE, THREADS) < 1 or not 0 < TIME_LIMIT_HOURS < float(
    "inf"
):
    raise ValueError("Training counts and time limit must be positive")
source_record = json.loads((BASELINE_RUN / "run.json").read_text())
for key, path in (("state_zarr", DATA), ("co2_netcdf", CO2)):
    if Path(source_record["source"][key]).resolve() != path.resolve():
        raise ValueError("Keep the original frozen data/forcing for this experiment")
for key, period in (
    ("training_period", TRAIN_PERIOD),
    ("validation_period", VALIDATION_PERIOD),
):
    if source_record[key] != [period.start, period.stop]:
        raise ValueError("Keep the original frozen training/validation periods")
torch.set_num_threads(THREADS)
device = torch.device(DEVICE)
if RUN_DIR.resolve() == BASELINE_RUN.resolve():
    raise ValueError("Use a new run directory for the new conditioning experiment")
if (
    RUN_DIR.exists()
    and any(p.name not in ("logs", "run.json") for p in RUN_DIR.iterdir())
    and not (RUN_DIR / "experiment.json").exists()
):
    raise FileExistsError("Destination already contains a different run")
create_run(
    RUN_DIR,
    state_path=DATA,
    co2_path=CO2,
    training_period=TRAIN_PERIOD,
    validation_period=VALIDATION_PERIOD,
)
guard_cache(
    RUN_DIR / "experiment.json",
    dict(
        experiment="bypass_sic_log_co2_seasonal64_beta_vae",
        baseline_run=str(BASELINE_RUN.resolve()),
        baseline_files={
            f"{component}/{filename}": file_digest(BASELINE_RUN / component / filename)
            for component in ("atmosphere", "ocean")
            for filename in ("setup.pt", "initial_weights.pt")
        },
        film_hidden_width=FILM_HIDDEN_WIDTH,
        film_month_width=FILM_MONTH_WIDTH,
        film_month_depth=FILM_MONTH_DEPTH,
        film_co2_width=FILM_CO2_WIDTH,
        film_co2_depth=FILM_CO2_DEPTH,
        co2_transform=CO2_TRANSFORM,
        co2_reference_ppm=CO2_REFERENCE_PPM,
        loss="sampled equal-variable normalized area MSE + beta * mean latent KL",
        beta=BETA,
        kl_reduction="mean over samples, nodes and channels",
        inference="posterior mean; fitted latent normalizer only for diffusion cache",
        fresh_components=["atmosphere", "ocean"],
    ),
)
# Open the same physical source once; select each component explicitly below.
source = open_state_dataset(DATA)
statics = static_fields(source)
co2 = open_co2(CO2)
grid = make_equiangular_grid_from_xarray(statics.lat, statics.lon, name="grid")
geometry = build_mesh_hierarchy(
    nlat=len(statics.lat),
    nlon=len(statics.lon),
    grid=grid,
    mesh_levels=MESH_LEVELS,
    rotation_degrees=ROTATION,
)
latitudes = torch.tensor(statics.lat.values, dtype=torch.float32, device=device)

# Reuse preprocessing and epoch-zero tensors, never the baseline's trained weights.
for component, names, mask_policy in (
    ("atmosphere", ATMOSPHERE_VARIABLES, ATMOSPHERE_MASK_POLICY),
    ("ocean", OCEAN_VARIABLES, OCEAN_MASK_POLICY),
):
    deadline = perf_counter() + TIME_LIMIT_HOURS * 3600
    directory = RUN_DIR / component
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logger = training_logger(directory)
    model_path = directory / "model.pt"
    if model_path.exists() and not RESUME:
        raise FileExistsError("Selected AE exists; choose a new RUN_DIR or RESUME=True")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    original_setup = load_checkpoint(BASELINE_RUN / component / "setup.pt")
    preprocessor = deepcopy(original_setup["preprocessor"])
    if names != [v.name for v in preprocessor.variables]:
        raise ValueError("Keep the baseline component's variables and their order")
    if component == "ocean" and ("sic" not in names or "sivol" in names):
        raise ValueError("Keep SIC as the only sea-ice variable")
    if (
        preprocessor.co2_transform != CO2_TRANSFORM
        or preprocessor.co2_reference_ppm != CO2_REFERENCE_PPM
    ):
        raise ValueError("Keep the completed baseline's log(CO2 / 280) encoding")
    # Physical transforms, centers, scales, masks and static-field statistics are
    # copied exactly, including log-CO2. Stored ppm moments remain unused.
    preprocessor.co2_transform = CO2_TRANSFORM
    preprocessor.co2_reference_ppm = CO2_REFERENCE_PPM
    preprocessor.variables = [replace(v, weight=1.0) for v in preprocessor.variables]
    variables = preprocessor.variables
    fields = source[names]
    validate_units(fields, variables)
    training_fields = fields.sel(time=TRAIN_PERIOD)
    validation_fields = fields.sel(time=VALIDATION_PERIOD)
    for split in (training_fields, validation_fields):
        validate_fields(split, names, statics)
    if LOAD_IN_MEMORY:
        logger.info("Loading %s training and validation fields", component)
        training_fields.load()
        validation_fields.load()

    if preprocessor.centering != CENTERING:
        raise ValueError("Keep the baseline's annual-zonal centering")
    xr_statics = original_setup["statics"]
    if not statics.equals(xr_statics):
        raise ValueError("Physical statics differ from frozen's preprocessing")
    autoencoder = Autoencoder(
        channels=len(variables),
        geometry=geometry,
        statics=preprocessor.static_tensor(statics),
        preprocessor=preprocessor,
        grid_shape=(len(statics.lat), len(statics.lon)),
        width=WIDTH,
        film_hidden_width=FILM_HIDDEN_WIDTH,
        film_month_width=FILM_MONTH_WIDTH,
        film_month_depth=FILM_MONTH_DEPTH,
        film_co2_width=FILM_CO2_WIDTH,
        film_co2_depth=FILM_CO2_DEPTH,
        latent_channels=LATENT_CHANNELS,
        refiners=REFINERS,
        condition_on_co2=CONDITION_ON_CO2,
        calendar="monthly",
        mask_aware=component == "ocean",
        mask_policy=mask_policy,
        legacy_boolean_masks=False,
        refiner_mlp_ratio=REFINER_MLP_RATIO,
        residual_film_only=RESIDUAL_FILM_ONLY,
        transfer_bypass=TRANSFER_BYPASS,
        condition_transfers=CONDITION_TRANSFERS,
        encoder_full_path_film=ENCODER_FULL_PATH_FILM,
        variational=True,
    ).to(device)
    # Require a carbon copy of the baseline architecture apart from the variance
    # head. Restore its original random initialization for a matched comparison.
    parameters = autoencoder_parameters(autoencoder)
    parameters.pop("variational")
    if parameters != original_setup["parameters"]:
        raise ValueError("Keep the baseline architecture; only add variational=True")
    original_initial = load_checkpoint(BASELINE_RUN / component / "initial_weights.pt")
    if original_initial["epoch"] != 0:
        raise ValueError(
            "This experiment must start from epoch zero, not trained weights"
        )
    missing, unexpected = autoencoder.load_state_dict(
        original_initial["model"], strict=False
    )
    if (
        set(missing)
        != {
            "encoder.log_variance_projection.weight",
            "encoder.log_variance_projection.bias",
        }
        or unexpected
    ):
        raise ValueError("Baseline initial weights do not match the VAE")
    initial_hash = record_initial_weights(
        autoencoder,
        directory / "initial_weights.pt",
        RUN_DIR / f"{component}_initial_weights.pt",
    )
    objective = dict(
        experiment="bypass_sic_log_co2_seasonal64_beta_vae",
        beta=BETA,
        kl_reduction="mean over samples, nodes and channels",
        prior="independent N(0, 1) at every latent node/channel, shared across months",
        log_variance_limits=[-20.0, 10.0],
        initial_log_variance=-4.0,
        inference="posterior mean",
        baseline_initial_sha256=file_digest(
            BASELINE_RUN / component / "initial_weights.pt"
        ),
        component=component,
        baseline_run=str(BASELINE_RUN),
        baseline_preprocessing_sha256=file_digest(
            BASELINE_RUN / component / "setup.pt"
        ),
        film_hidden_width=FILM_HIDDEN_WIDTH,
        film_month_width=FILM_MONTH_WIDTH,
        film_month_depth=FILM_MONTH_DEPTH,
        film_co2_width=FILM_CO2_WIDTH,
        film_co2_depth=FILM_CO2_DEPTH,
        co2_transform=CO2_TRANSFORM,
        co2_reference_ppm=CO2_REFERENCE_PPM,
        mask_policy=mask_policy,
        variables=names,
        normalized_variable_weights=[1.0 / len(names)] * len(names),
        initial_state_sha256=initial_hash,
        training_period=[TRAIN_PERIOD.start, TRAIN_PERIOD.stop],
        validation_period=[VALIDATION_PERIOD.start, VALIDATION_PERIOD.stop],
        selection="fixed-seed sampled validation MSE + beta * mean latent KL; EMA weights",
    )
    objective_path = directory / "objective.json"
    guard_cache(objective_path, objective)
    logger.info("Run: %s", RUN_DIR)
    logger.info(
        "Beta-VAE: beta=%g | KL averaged over all latent coordinates | "
        "sampled reconstruction for training/selection; posterior mean for inference",
        BETA,
    )
    logger.info(
        "Fresh %s | mask=%s | %d equally weighted variables",
        component,
        mask_policy,
        len(names),
    )
    logger.info("Physical preprocessing copied from: %s", BASELINE_RUN / component)
    counts = dict(state=0, statics=0, month=0, co2=0)
    # named_parameters counts shared encoder/decoder FiLM weights only once.
    for name, parameter in autoencoder.named_parameters():
        category = "state"
        if ".film." in name:
            category = (
                "month"
                if ".month" in name
                else "co2" if ".co2_shift." in name else "statics"
            )
        counts[category] += parameter.numel()
    total = sum(counts.values())
    guard_cache(directory / "parameter_counts.json", dict(counts, total=total))
    logger.info("Unique parameter counts: %s; total %s", counts, f"{total:,}")
    logger.info(
        "Budget state+statics/month/CO2: %.1f%% / %.1f%% / %.1f%%",
        100 * (counts["state"] + counts["statics"]) / total,
        100 * counts["month"] / total,
        100 * counts["co2"] / total,
    )
    logger.info(
        "%s | %s | %s meshes | %s refiners per encoder/decoder | %s parameters",
        component,
        device,
        MESH_LEVELS,
        REFINERS,
        f"{sum(p.numel() for p in autoencoder.parameters()):,}",
    )
    logger.info(
        "Encoder full-path FiLM: %s | encoder pooling bypass: %s | decoder interpolation bypass: %s",
        autoencoder.encoder.full_path_film,
        autoencoder.encoder.transfer_bypass,
        autoencoder.decoder.transfer_bypass,
    )
    logger.info(
        "Bypass FiLM: raw pooling/interpolation, refiner skips and decoder output; conditioned learned corrections | ECC-only refiners"
    )
    logger.info(
        "FiLM: month + local statics + CO2=%s (%s); training mean=%.9g ppm, std=%.9g ppm; no jitter/dropout",
        CONDITION_ON_CO2,
        CO2_TRANSFORM,
        preprocessor.co2_mean,
        preprocessor.co2_std,
    )
    logger.info(
        "CO2 feature: log(ppm / %g); no centering, standardization, jitter or dropout",
        CO2_REFERENCE_PPM,
    )
    logger.info(
        "AdamW: lr=%g, weight_decay=%g, batch=%d | EMA=%g | max epochs=%d, patience=%d",
        LEARNING_RATE,
        WEIGHT_DECAY,
        BATCH_SIZE,
        EMA_DECAY,
        EPOCHS,
        PATIENCE,
    )
    for variable in variables:
        stats = preprocessor.stats[variable.name]
        logger.info(
            "%s: %s transform | %s centering, %s scaling | %d learning cells",
            variable.name,
            variable.transform,
            CENTERING,
            "unweighted shared std",
            int(stats["mask"].sum()),
        )
    save_autoencoder_setup(
        directory,
        autoencoder,
        preprocessor,
        statics,
        training_fields,
        validation_fields,
        co2,
    )
    training_data = ComponentStates(training_fields, component, preprocessor, co2)
    validation_data = ComponentStates(validation_fields, component, preprocessor, co2)
    training_loader = None
    validation_loader = DataLoader(
        validation_data, batch_size=BATCH_SIZE, shuffle=False
    )
    optimizer = torch.optim.AdamW(
        autoencoder.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        eps=OPTIMIZER_EPS,
    )
    ema = EMA(autoencoder, EMA_DECAY)
    # Restoring progress also restores the optimizer, EMA and random state.
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    progress = load_training_progress(
        directory,
        autoencoder,
        optimizer,
        ema,
        resume=RESUME,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        seed=SEED,
        validation_seeds=(VALIDATION_SEED,),
        objective_digest=file_digest(objective_path),
        reconstruction_loss="sampled_normalized_variable_area_mse_plus_mean_kl",
    )
    first_epoch = progress.epoch + 1
    if model_path.exists():
        logger.info("Keeping the selected AE; checking its latent cache.")
        first_epoch = EPOCHS + 1

    # Training and validation are here, in ordinary Python. The loss is MSE in
    # preprocessed coordinates, with valid-cell cosine-latitude weights normalized
    # separately for each variable. The ordinary mean combines variables equally.
    try:
        for epoch in range(first_epoch, EPOCHS + 1):
            if progress.stale_epochs >= PATIENCE:
                break
            started = perf_counter()
            autoencoder.train()
            generator = torch.Generator().manual_seed(SEED + epoch)
            training_loader = DataLoader(
                training_data, batch_size=BATCH_SIZE, shuffle=True, generator=generator
            )
            train_sum, train_count = 0.0, 0
            train_kl_sum = 0.0
            train_mse = torch.zeros(len(variables), dtype=torch.float64)
            train_physical_mse = torch.zeros_like(train_mse)
            for state, physical, month, co2_value in training_loader:
                state = state.to(device)
                month = month.to(device)
                co2_value = co2_value.to(device)
                check_time_limit(deadline)
                optimizer.zero_grad(set_to_none=True)
                prediction, mean, log_variance = autoencoder.sample_reconstruction(
                    state, month, co2_value
                )
                per_field = reconstruction_mse(prediction, state, latitudes)
                kl = standard_normal_kl(mean, log_variance)
                loss = per_field.mean() + BETA * kl
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite beta-VAE loss")
                loss.backward()
                optimizer.step()
                progress.optimizer_steps += 1
                ema.update(autoencoder, progress.optimizer_steps)
                train_sum += len(state) * float(loss.detach())
                train_kl_sum += len(state) * float(kl.detach())
                train_count += len(state)
                # Undo centering/scaling AND nonlinear transforms before physical RMSE.
                physical_mse = reconstruction_mse(
                    autoencoder.to_physical(prediction.detach()),
                    physical.to(device),
                    latitudes,
                )
                if not torch.isfinite(physical_mse).all():
                    raise FloatingPointError("Nonfinite physical-space training error")
                train_mse += len(state) * per_field.detach().cpu().double()
                train_physical_mse += len(state) * physical_mse.cpu().double()
            train_loss = train_sum / train_count

            autoencoder.eval()
            validation_sum, validation_count = 0.0, 0
            validation_kl_sum = 0.0
            validation_mse = torch.zeros_like(train_mse)
            validation_physical_mse = torch.zeros_like(train_mse)
            validation_mean_mse = torch.zeros_like(train_mse)
            validation_mean_physical_mse = torch.zeros_like(train_mse)
            posterior_mean_squared_sum, posterior_variance_sum = 0.0, 0.0
            with (
                ema.applied(autoencoder),
                torch.no_grad(),
                fixed_rng(VALIDATION_SEED, device),
            ):
                for state, physical, month, co2_value in validation_loader:
                    check_time_limit(deadline)
                    state = state.to(device)
                    month = month.to(device)
                    co2_value = co2_value.to(device)
                    prediction, mean, log_variance = autoencoder.sample_reconstruction(
                        state, month, co2_value
                    )
                    per_field = reconstruction_mse(prediction, state, latitudes)
                    kl = standard_normal_kl(mean, log_variance)
                    validation_sum += len(state) * float(per_field.mean() + BETA * kl)
                    validation_kl_sum += len(state) * float(kl)
                    validation_count += len(state)
                    posterior_mean_squared_sum += len(state) * float(
                        mean.square().mean()
                    )
                    posterior_variance_sum += len(state) * float(
                        log_variance.exp().mean()
                    )
                    physical_mse = reconstruction_mse(
                        autoencoder.to_physical(prediction),
                        physical.to(device),
                        latitudes,
                    )
                    if not torch.isfinite(physical_mse).all():
                        raise FloatingPointError(
                            "Nonfinite physical-space validation error"
                        )
                    validation_mse += len(state) * per_field.cpu().double()
                    validation_physical_mse += len(state) * physical_mse.cpu().double()
                    # An extra decode only during validation gives a deterministic
                    # reconstruction metric comparable to the original AE. Reuse
                    # the same encoder pass and the ocean's physical support mask.
                    node_mask = (
                        torch.isfinite(state[:, 0]) if autoencoder.mask_aware else None
                    )
                    mean_prediction = autoencoder.decode(
                        mean, month, co2_value, node_mask=node_mask
                    )
                    mean_mse = reconstruction_mse(mean_prediction, state, latitudes)
                    mean_physical_mse = reconstruction_mse(
                        autoencoder.to_physical(mean_prediction),
                        physical.to(device),
                        latitudes,
                    )
                    if (
                        not torch.isfinite(mean_physical_mse).all()
                        or not torch.isfinite(mean_mse).all()
                    ):
                        raise FloatingPointError(
                            "Nonfinite posterior-mean validation error"
                        )
                    validation_mean_mse += len(state) * mean_mse.cpu().double()
                    validation_mean_physical_mse += (
                        len(state) * mean_physical_mse.cpu().double()
                    )
            validation_loss = validation_sum / validation_count
            if not np.isfinite(validation_loss):
                raise FloatingPointError("Nonfinite validation loss")

            # Select the best EMA, and count epochs without a meaningful improvement.
            if validation_loss < progress.best_validation:
                progress.best_validation = validation_loss
                save_best_weights(directory, ema, epoch, validation_loss)
            if validation_loss < progress.patience_best - MIN_DELTA:
                progress.patience_best = validation_loss
                progress.stale_epochs = 0
            else:
                progress.stale_epochs += 1
            progress.epoch = epoch
            train_rmse = (train_physical_mse / train_count).sqrt()
            validation_rmse = (validation_physical_mse / validation_count).sqrt()
            train_normalized_rmse = (train_mse / train_count).sqrt()
            validation_normalized_rmse = (validation_mse / validation_count).sqrt()
            mean_rmse = (validation_mean_physical_mse / validation_count).sqrt()
            epoch_seconds = perf_counter() - started  # training and validation
            add_autoencoder_history(
                progress,
                train_loss,
                validation_loss,
                epoch_seconds,
                variables=variables,
                train_rmse=train_rmse,
                validation_rmse=validation_rmse,
                train_normalized_rmse=train_normalized_rmse,
                validation_normalized_rmse=validation_normalized_rmse,
            )
            progress.history[-1]["train_equal_variable_mse"] = float(
                (train_mse / train_count).mean()
            )
            progress.history[-1]["validation_equal_variable_mse"] = float(
                (validation_mse / validation_count).mean()
            )
            progress.history[-1].update(
                beta=BETA,
                train_kl_per_coordinate=train_kl_sum / train_count,
                validation_kl_per_coordinate=validation_kl_sum / validation_count,
                validation_mean_reconstruction_mse=float(
                    (validation_mean_mse / validation_count).mean()
                ),
                validation_posterior_mean_squared=posterior_mean_squared_sum
                / validation_count,
                validation_posterior_variance=posterior_variance_sum / validation_count,
            )
            for index, variable in enumerate(variables):
                progress.history[-1][f"val_mean_rmse_{variable.name}"] = float(
                    mean_rmse[index]
                )
            save_training_progress(directory, autoencoder, optimizer, ema, progress)
            logger.info(
                f"Epoch {epoch:04d} | train {train_loss:.6f} | validation {validation_loss:.6f}"
                f" | {epoch_seconds:.1f} s/epoch"
                f" | stale {progress.stale_epochs}/{PATIENCE}"
            )
            logger.info(
                "  sampled reconstruction MSE train %.6f validation %.6f | "
                "KL/coordinate train %.6g validation %.6g (weighted %.6g) | "
                "posterior-mean validation MSE %.6f",
                float((train_mse / train_count).mean()),
                float((validation_mse / validation_count).mean()),
                train_kl_sum / train_count,
                validation_kl_sum / validation_count,
                BETA * validation_kl_sum / validation_count,
                float((validation_mean_mse / validation_count).mean()),
            )
            logger.info(
                "  posterior diagnostics: E[mean^2] %.6g | E[variance] %.6g",
                posterior_mean_squared_sum / validation_count,
                posterior_variance_sum / validation_count,
            )

            for index, variable in enumerate(variables):
                units = variable.units or training_fields[variable.name].attrs.get(
                    "units", "unspecified units"
                )
                logger.info(
                    "  %s [%s] | sampled physical RMSE train %.6g validation %.6g | "
                    "sampled normalized RMSE train %.6g validation %.6g | posterior-mean physical RMSE validation %.6g",
                    variable.name,
                    units,
                    train_rmse[index],
                    validation_rmse[index],
                    train_normalized_rmse[index],
                    validation_normalized_rmse[index],
                    mean_rmse[index],
                )

    except TrainingTimeLimit:
        if not (directory / "best.pt").exists():
            raise RuntimeError("Time limit reached before a validated epoch")
        logger.info("Time limit reached; selecting the best completed epoch")
    selected_epoch = select_best_weights(directory, autoencoder)

    # Cache posterior MEANS, not stochastic draws. The usual fitted per-channel
    # diffusion scaler is applied only to this cache, never inside the VAE/KL.
    # Freeze the selected AE and encode each split once. The next script reads these
    # tensors directly; it does not retrain the AE or refit its normalization.
    if (directory / "latents.pt").exists():
        autoencoder.latent_normalizer = load_latents(RUN_DIR, component)["normalizer"]
    else:
        encoded_splits = []
        with torch.no_grad():
            for split_data in (training_data, validation_data):
                encoded_batches = []
                loader = DataLoader(split_data, batch_size=BATCH_SIZE, shuffle=False)
                for state, physical, month, co2_value in loader:
                    latent = autoencoder.encode(
                        state.to(device),
                        month.to(device),
                        co2_value.to(device),
                    )
                    encoded_batches.append(latent.cpu())
                encoded_splits.append(torch.cat(encoded_batches))
        del split_data, loader
        training_latents, validation_latents = encoded_splits
        autoencoder.latent_normalizer.fit(training_latents)
        save_latent_cache(
            directory,
            training_latents,
            validation_latents,
            autoencoder.latent_normalizer,
            training_fields.time,
            validation_fields.time,
        )
        del encoded_splits, encoded_batches, training_latents, validation_latents
    # A portable file contains the selected AE, fitted preprocessing and latent scaler.
    if not (directory / "autoencoder.pt").exists():
        autoencoder.save(directory / "autoencoder.pt")
    logger.info(
        f"Selected epoch {selected_epoch}; saved AE and latent cache in {directory}"
    )

    lock.close()

    # Release this component before loading the next one.
    del autoencoder, optimizer, ema, training_loader, validation_loader
    del (
        training_data,
        validation_data,
        training_fields,
        validation_fields,
        fields,
        split,
    )
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

source.close()
co2.close()
