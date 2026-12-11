"""Train the two release beta-VAEs, then cache normalized posterior means.

The loops and scientific choices are here. _support only handles files, running
metrics and interruption. Rerunning the same command resumes an interrupted epoch.
"""

import fcntl
from functools import partial
import gc
import random
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monthly_diffusion import Autoencoder, Preprocessor, select_variables
from monthly_diffusion.checkpoints import (
    atomic_save,
    load_checkpoint,
    load_latents,
    file_digest,
    autoencoder_parameters,
)
from monthly_diffusion.loading import load_normalizer
from monthly_diffusion.data import (
    open_state_dataset,
    static_fields,
    open_co2,
    ComponentStates,
    select_period,
)
from monthly_diffusion.mesh import (
    make_equiangular_grid_from_xarray,
    build_mesh_hierarchy,
)
from monthly_diffusion.losses import reconstruction_mse, standard_normal_kl
from monthly_diffusion.rollout import fixed_rng, co2_values
from _support.arguments import training_arguments
from _support.ema import EMA
from _support.identity import guard_cache, record_initial_weights
from _support.logging import training_logger
from _support.metrics import AEMetrics, report_autoencoder
from _support.run_files import create_run
from _support.files import (
    save_autoencoder_setup,
    load_training_progress,
    save_best_weights,
    save_training_progress,
    select_best_weights,
    save_latent_cache,
)
from _support.time_limit import TrainingTimeLimit, check_time_limit

args = training_arguments(__doc__, autoencoders=True)
RUN_DIR, DATA, CO2 = args.run.resolve(), args.data.resolve(), args.co2.resolve()
TRAIN_PERIOD, VALIDATION_PERIOD = slice(*args.train), slice(*args.validation)
DEVICE, THREADS, SEED, EPOCHS = args.device, args.threads, args.seed, args.epochs
TIME_LIMIT_HOURS = args.walltime_hours

# Frozen scientific choices (provenance/baseline.json).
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
WIDTH, LATENT_CHANNELS = 32, 4
MESH_LEVELS, REFINERS, ROTATION = (4, 3, 2), (6, 6, 4), (17, 23, 11)
FILM_MONTH_WIDTH, FILM_MONTH_DEPTH = 64, 7
FILM_CO2_WIDTH, FILM_CO2_DEPTH = 64, 2
BETA, BATCH_SIZE = 0.01, 4
LEARNING_RATE, WEIGHT_DECAY, OPTIMIZER_EPS = 1.0e-3, 1.0e-4, 1.0e-6
EMA_DECAY, PATIENCE, MIN_DELTA = 0.995, 5, 1.0e-4
VALIDATION_SEED = 271828

torch.set_num_threads(THREADS)
device = torch.device(DEVICE)
deadline = perf_counter() + TIME_LIMIT_HOURS * 3600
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
        experiment="release_beta_vae",
        beta=BETA,
        parity_reference="c73f3b7424ed368c625cf91fe47f67b3ad124ee6",
    ),
)
source = open_state_dataset(DATA)
statics, co2 = static_fields(source), open_co2(CO2)
grid = make_equiangular_grid_from_xarray(statics.lat, statics.lon, name="grid")
geometry = build_mesh_hierarchy(
    nlat=len(statics.lat),
    nlon=len(statics.lon),
    grid=grid,
    mesh_levels=MESH_LEVELS,
    rotation_degrees=ROTATION,
)
latitudes = torch.tensor(statics.lat.values, dtype=torch.float32, device=device)

for component, names in (
    ("atmosphere", ATMOSPHERE_VARIABLES),
    ("ocean", OCEAN_VARIABLES),
):
    directory = RUN_DIR / component
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logger = training_logger(directory)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    variables = select_variables(names, component)
    needs_samples = not (
        (directory / "model.pt").exists() and (directory / "latents.pt").exists()
    )
    training_fields = select_period(source[names], TRAIN_PERIOD)
    validation_fields = select_period(source[names], VALIDATION_PERIOD)
    if not args.stream and needs_samples:
        training_fields.load()
        validation_fields.load()
    # Load fitted statistics on resume. A new case fits only its training months.
    if (directory / "setup.pt").exists():
        preprocessor = load_checkpoint(directory / "setup.pt")["preprocessor"]
    else:
        preprocessor = Preprocessor(
            variables,
            centering="annual_zonal",
            gridpoint_scaling="local",
            mask_constant_cells=False,
            ocean_support="per_variable",
            co2_transform="log_ratio",
        )
        preprocessor.fit_component(
            training_fields, component, statics, co2_values(co2, training_fields.time)
        )
    autoencoder = Autoencoder(
        len(variables),
        geometry,
        (len(statics.lat), len(statics.lon)),
        statics=preprocessor.static_tensor(statics),
        preprocessor=preprocessor,
        width=WIDTH,
        latent_channels=LATENT_CHANNELS,
        refiners=REFINERS,
        film_month_width=FILM_MONTH_WIDTH,
        film_month_depth=FILM_MONTH_DEPTH,
        film_co2_width=FILM_CO2_WIDTH,
        film_co2_depth=FILM_CO2_DEPTH,
        mask_aware=component == "ocean",
    ).to(device)
    initial_hash = record_initial_weights(
        autoencoder, directory / "initial_weights.pt", directory / "initial_weights.pt"
    )
    objective_path = directory / "objective.json"
    guard_cache(
        objective_path,
        dict(
            architecture=autoencoder_parameters(autoencoder),
            beta=BETA,
            reconstruction="equal_variable_area_mse",
            latent_cache="posterior_means",
            initial_state_sha256=initial_hash,
        ),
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
    if not args.stream and needs_samples:
        started = perf_counter()
        logger.info("Preparing normalized inputs and physical targets once on CPU")
        try:
            training_data = training_data.materialize(
                check_interruption=partial(check_time_limit, deadline)
            )
            validation_data = validation_data.materialize(
                check_interruption=partial(check_time_limit, deadline)
            )
        except TrainingTimeLimit:
            logger.info("Interrupted while preparing inputs; rerun to resume training.")
            lock.close()
            source.close()
            co2.close()
            raise SystemExit(75)
        cache_bytes = sum(
            tensor.numel() * tensor.element_size()
            for data in (training_data, validation_data)
            for tensor in data.tensors
        )
        logger.info(
            "Prepared %d training / %d validation months in %.1f s; CPU tensors %.2f GiB",
            len(training_data),
            len(validation_data),
            perf_counter() - started,
            cache_bytes / 1024**3,
        )
        # Keep coordinates for the posterior-mean cache, release the raw arrays.
        training_fields = training_fields.drop_vars(names)
        validation_fields = validation_fields.drop_vars(names)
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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    progress = load_training_progress(
        directory,
        autoencoder,
        optimizer,
        ema,
        resume=True,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        seed=SEED,
        validation_seeds=(VALIDATION_SEED,),
        objective_digest=file_digest(objective_path),
        reconstruction_loss="sampled_normalized_variable_area_mse_plus_mean_kl",
    )
    loader = None
    first_epoch = (
        EPOCHS + 1 if (directory / "model.pt").exists() else progress.epoch + 1
    )
    logger.info(
        "%s | %d parameters | next epoch %d",
        component,
        sum(p.numel() for p in autoencoder.parameters()),
        first_epoch,
    )
    try:
        for epoch in range(first_epoch, EPOCHS + 1):
            if progress.stale_epochs >= PATIENCE:
                break
            started = perf_counter()
            autoencoder.train()
            loader = DataLoader(
                training_data,
                batch_size=BATCH_SIZE,
                shuffle=True,
                generator=torch.Generator().manual_seed(SEED + epoch),
            )
            train = AEMetrics(len(variables))
            for state, physical, month, ppm in loader:
                check_time_limit(deadline)
                state, month, ppm = state.to(device), month.to(device), ppm.to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction, mean, log_variance = autoencoder.sample_reconstruction(
                    state, month, ppm
                )
                mse = reconstruction_mse(prediction, state, latitudes)
                kl = standard_normal_kl(mean, log_variance)
                loss = mse.mean() + BETA * kl
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite beta-VAE loss")
                loss.backward()
                optimizer.step()
                progress.optimizer_steps += 1
                ema.update(autoencoder, progress.optimizer_steps)
                physical_mse = reconstruction_mse(
                    autoencoder.to_physical(prediction.detach()),
                    physical.to(device),
                    latitudes,
                )
                train.add(len(state), loss, kl, mse, physical_mse)
            autoencoder.eval()
            val = AEMetrics(len(variables))
            with (
                ema.applied(autoencoder),
                torch.no_grad(),
                fixed_rng(VALIDATION_SEED, device),
            ):
                for state, physical, month, ppm in validation_loader:
                    check_time_limit(deadline)
                    state, month, ppm = (
                        state.to(device),
                        month.to(device),
                        ppm.to(device),
                    )
                    prediction, mean, log_variance = autoencoder.sample_reconstruction(
                        state, month, ppm
                    )
                    mse = reconstruction_mse(prediction, state, latitudes)
                    kl = standard_normal_kl(mean, log_variance)
                    physical_mse = reconstruction_mse(
                        autoencoder.to_physical(prediction),
                        physical.to(device),
                        latitudes,
                    )
                    # Selection uses a fixed posterior draw; also report deterministic reconstruction.
                    mask = (
                        torch.isfinite(state[:, 0]) if autoencoder.mask_aware else None
                    )
                    decoded_mean = autoencoder.decode(mean, month, ppm, node_mask=mask)
                    mean_mse = reconstruction_mse(decoded_mean, state, latitudes)
                    mean_physical = reconstruction_mse(
                        autoencoder.to_physical(decoded_mean),
                        physical.to(device),
                        latitudes,
                    )
                    val.add(
                        len(state),
                        mse.mean() + BETA * kl,
                        kl,
                        mse,
                        physical_mse,
                        mean_mse=mean_mse,
                        mean_physical=mean_physical,
                        mean=mean,
                        log_variance=log_variance,
                    )
            score = val.loss / val.count
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation loss")
            if score < progress.best_validation:
                progress.best_validation = score
                save_best_weights(directory, ema, epoch, score)
            if score < progress.patience_best - MIN_DELTA:
                progress.patience_best, progress.stale_epochs = score, 0
            else:
                progress.stale_epochs += 1
            progress.epoch = epoch
            report_autoencoder(
                progress,
                train,
                val,
                variables,
                perf_counter() - started,
                logger,
                BETA,
                PATIENCE,
            )
            save_training_progress(directory, autoencoder, optimizer, ema, progress)
    except TrainingTimeLimit:
        logger.info(
            "Interrupted. Rerun this command: latest.pt retains the last complete epoch (or epoch zero)."
        )
        lock.close()
        source.close()
        co2.close()
        raise SystemExit(75)
    # Only epoch-budget exhaustion or early stopping can publish a selected model.
    selected_epoch = select_best_weights(directory, autoencoder)
    if (directory / "latents.pt").exists():
        autoencoder.latent_normalizer = load_latents(RUN_DIR, component)["normalizer"]
    else:
        encoded_splits = []
        with torch.no_grad():
            for data in (training_data, validation_data):
                batches = []
                for state, physical, month, ppm in DataLoader(
                    data, batch_size=BATCH_SIZE, shuffle=False
                ):
                    try:
                        check_time_limit(deadline)
                    except TrainingTimeLimit:
                        logger.info(
                            "Interrupted while caching posterior means; rerun to finish the cache."
                        )
                        raise SystemExit(75)
                    batches.append(
                        autoencoder.encode(
                            state.to(device), month.to(device), ppm.to(device)
                        ).cpu()
                    )
                encoded_splits.append(torch.cat(batches))
        autoencoder.latent_normalizer.fit(encoded_splits[0])
        save_latent_cache(
            directory,
            *encoded_splits,
            autoencoder.latent_normalizer,
            training_fields.time,
            validation_fields.time,
        )
        del encoded_splits, batches, data
    # A job can stop between committing the cache and its tiny scaler sidecar.
    # The fitted cache already contains these moments; never refit on resume.
    if not (directory / "normalizer.pt").exists():
        atomic_save(load_normalizer(RUN_DIR, component), directory / "normalizer.pt")
    if not (directory / "autoencoder.pt").exists():
        autoencoder.save(directory / "autoencoder.pt")
    logger.info(
        "Selected epoch %d; saved posterior means and fitted scaler", selected_epoch
    )
    lock.close()
    del (
        autoencoder,
        optimizer,
        ema,
        training_data,
        validation_data,
        validation_loader,
        loader,
    )
    del training_fields, validation_fields
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
source.close()
co2.close()
