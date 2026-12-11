"""Train a coupled two-block factorized-FiLM DiT on final beta=0.01 VAE means.

Two observed history months (AR2), then three supervised forecast months.
A fresh calibrated AR1 noise chain supplies both target corruption and the
terminal noise used to generate the next history. All settings are below.
"""

import sys
import random
import fcntl
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monthly_diffusion.diffusion import CoupledLatentDiffusion, TIMESTEPS
from monthly_diffusion.checkpoints import (
    load_checkpoint,
    load_latents,
    file_digest,
    diffusion_parameters,
)
from monthly_diffusion.rollout import fixed_rng, co2_values
from monthly_diffusion.data import load_training_latents, load_run_co2, open_co2
from monthly_diffusion.data import LatentSequences
from _support.run_files import prepare_transition_run
from _support.arguments import training_arguments
from monthly_diffusion.calibration import load_noise_calibration
from _support.ema import EMA
from monthly_diffusion.losses import rollout_loss, DiffusionLoss
from _support.time_limit import TrainingTimeLimit, check_time_limit
from _support.files import (
    save_diffusion_setup,
    load_training_progress,
    save_best_weights,
    save_training_progress,
    add_diffusion_history,
    select_best_weights,
)

args = training_arguments(__doc__)
SOURCE_RUN = args.ae_run.resolve()
RUN_DIR = args.run.resolve()
DEVICE, THREADS, SEED, EPOCHS = args.device, args.threads, args.seed, args.epochs
TIME_LIMIT_HOURS = args.walltime_hours
RESUME = True

LATENT_CHANNELS = 4  # use the existing AE caches without re-encoding
LATENT_NODES = 162  # M2
AE_WIDTH = 32
AE_MESH_LEVELS = (4, 3, 2)
WIDTH = 152
CALENDAR_WIDTH = 304  # Larger calendar MLP; separate per-block affine heads.
DEPTH = 2  # 2,068,152 total parameters across atmosphere and ocean.
HEADS = 8  # 19 features/head in self- and cross-attention.
FFN_RATIO = 1.55
TIME_EMBEDDING_CHANNELS = 64
SAMPLER_TIMESTEPS = TIMESTEPS
ATMOSPHERE_TAU, OCEAN_TAU = load_noise_calibration(SOURCE_RUN)
BATCH_SIZE = 4
PATIENCE = 5
MIN_DELTA = 1e-4  # applied to the unscaled validation objective
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
OPTIMIZER_EPS = 1e-6
EMA_DECAY = 0.995
ROLLOUT_STEPS = 3
LOSS_WEIGHT = 0.01  # original frozen gradient scale; logs show unscaled MSE
DETACH_HISTORY = False
MATCH_ROLLOUT_NOISE = True
VALIDATION_SEEDS = (271828, 314159)
CO2_TRANSFORM = "log_ratio"  # log(target-month ppm / 280), applied inside the model
CO2_REFERENCE_PPM = 280.0
CO2_DROPOUT = 0.0  # no jitter; same log-CO2 input as the AEs

if min(THREADS, BATCH_SIZE, EPOCHS, PATIENCE) < 1 or not 0 < TIME_LIMIT_HOURS < float(
    "inf"
):
    raise ValueError("Training counts and time limit must be positive")
torch.set_num_threads(THREADS)
device = torch.device(DEVICE)
deadline = perf_counter() + TIME_LIMIT_HOURS * 3600

if WIDTH % HEADS:
    raise ValueError("WIDTH must be divisible by HEADS")

for component in ("atmosphere", "ocean"):
    selected = load_checkpoint(SOURCE_RUN / component / "model.pt")
    p = selected["parameters"]
    if not (
        tuple(p["mesh_levels"]) == AE_MESH_LEVELS
        and p["width"] == AE_WIDTH
        and p["latent_channels"] == LATENT_CHANNELS
        and p.get("variational", False)
        and p["transfer_bypass"]
        and p["residual_film_only"]
        and p["condition_on_co2"]
        and p["mask_policy"] == "support"
        and p["film_month_width"] == 64
        and p["film_month_depth"] == 7
        and p["film_co2_width"] == 64
        and p["film_co2_depth"] == 2
    ):
        raise ValueError(f"{component}: expected the completed beta=0.01 VAE")
    cache = load_latents(SOURCE_RUN, component)
    scaler = cache["normalizer"]
    if not (
        scaler.mean.shape == scaler.std.shape == (LATENT_CHANNELS,)
        and torch.isfinite(scaler.mean).all()
        and torch.isfinite(scaler.std).all()
        and (scaler.std > 0).all()
    ):
        raise ValueError(f"{component}: expected the saved per-channel latent scaling")
    for split in ("training", "validation"):
        z = cache[split]
        if (
            z.ndim != 3
            or z.shape[1:] != (LATENT_NODES, LATENT_CHANNELS)
            or not torch.isfinite(z).all()
        ):
            raise ValueError(f"{component}/{split}: unexpected latent shape/values")
    print(
        f"{component}: selected AE epoch {selected['epoch']}; reusing {len(cache['training'])} training / {len(cache['validation'])} validation months",
        flush=True,
    )

# Relative links preserve the exact AE weights/scalers needed for later decoding.
# Training itself reads only the cached latents and small checkpoint metadata.
run = prepare_transition_run(SOURCE_RUN, RUN_DIR)
train_a, train_o, val_a, val_o, train_dates, val_dates = load_training_latents(run)
forcing = (
    open_co2(args.co2) if args.co2 else load_run_co2(run)
)  # Read only the small forcing file, not physical states.
train_co2 = co2_values(forcing, train_dates).values
val_co2 = co2_values(forcing, val_dates).values
forcing.close()
if not all(
    np.isfinite(values).all() and (values > 0).all() for values in (train_co2, val_co2)
):
    raise ValueError("Expected positive, finite CO2 aligned to every latent month")
co2_mean, co2_std = float(train_co2.mean()), float(train_co2.std())
if not co2_std > 0:
    raise ValueError("Training CO2 must have positive standard deviation")
for component in ("atmosphere", "ocean"):
    pp = load_checkpoint(SOURCE_RUN / component / "setup.pt")["preprocessor"]
    if getattr(pp, "co2_transform", "standardized") != CO2_TRANSFORM or not np.allclose(
        [co2_mean, co2_std], [pp.co2_mean, pp.co2_std], rtol=1e-10, atol=1e-10
    ):
        raise ValueError("CO2 training dates/scaling differ from the AEs")
training_data = LatentSequences(
    train_a, train_o, train_dates, ROLLOUT_STEPS, co2=train_co2
)
validation_data = LatentSequences(val_a, val_o, val_dates, ROLLOUT_STEPS, co2=val_co2)
validation_loader = DataLoader(validation_data, batch_size=BATCH_SIZE, shuffle=False)
directory = run / "diffusion"
directory.mkdir(exist_ok=True)
lock = (directory / "training.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

objective_path = directory / "objective.json"
objective = dict(
    ae_source_sha256=file_digest(run / "ae_source.json"),
    noise_calibration_sha256=file_digest(SOURCE_RUN / "calibration.json"),
    rollout_steps=3,
    detach_history=False,
    match_rollout_noise=True,
    loss_weight=0.01,
    co2_transform="log_ratio",
    seed=SEED,
    selection_metric="unscaled_validation_transition",
)
from _support.identity import guard_cache, record_initial_weights

guard_cache(objective_path, objective)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
model = CoupledLatentDiffusion(
    denoiser="factorized_frozen_dit",
    calendar_width=CALENDAR_WIDTH,
    atmosphere_latent_channels=LATENT_CHANNELS,
    ocean_latent_channels=LATENT_CHANNELS,
    n_latent_tokens=LATENT_NODES,
    width=WIDTH,
    depth=DEPTH,
    n_heads=HEADS,
    ffn_ratio=FFN_RATIO,
    time_embedding_channels=TIME_EMBEDDING_CHANNELS,
    atmosphere_tau=ATMOSPHERE_TAU,
    ocean_tau=OCEAN_TAU,
    coupling="jacobi",
    cross_gradients=False,
    condition_on_co2=True,
    co2_conditioning="film",
    co2_transform=CO2_TRANSFORM,
    co2_reference_ppm=CO2_REFERENCE_PPM,
    co2_mean=co2_mean,
    co2_std=co2_std,
    co2_dropout=CO2_DROPOUT,
    sampler_timesteps=SAMPLER_TIMESTEPS,
).to(device)
parameters = diffusion_parameters(model)
# Start with zero direct CO2 response; its factorized branch is learned.
with torch.no_grad():
    for head in (model.atmosphere, model.ocean):
        head.co2_mlp[-1].weight.zero_()
        head.co2_mlp[-1].bias.zero_()
record_initial_weights(
    model, directory / "initial_weights.pt", directory / "initial_weights.pt"
)
print(
    f"Coupled DiT: {sum(p.numel() for p in model.parameters()):,} parameters",
    flush=True,
)
save_diffusion_setup(directory, model, training_co2=train_co2, validation_co2=val_co2)
if (directory / "model.pt").exists():
    if not RESUME:
        raise FileExistsError(f"Selected transition already exists: {run}")
    print("Keeping completed VAE two-block factorized-FiLM transition", flush=True)
    lock.close()
    raise SystemExit(0)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    eps=OPTIMIZER_EPS,
)
ema = EMA(model, EMA_DECAY)
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
progress = load_training_progress(
    directory,
    model,
    optimizer,
    ema,
    resume=RESUME,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    patience=PATIENCE,
    min_delta=MIN_DELTA,
    seed=SEED,
    validation_seeds=VALIDATION_SEEDS,
    rollout_steps=ROLLOUT_STEPS,
    loss_weight=LOSS_WEIGHT,
    objective_digest=file_digest(objective_path),
)
print(
    f"Run: {run}\nVAE two-block factorized-FiLM DiT: {sum(p.numel() for p in model.parameters()):,} parameters; next epoch {progress.epoch+1}",
    flush=True,
)
print(
    f"AdamW: batch {BATCH_SIZE}, LR {LEARNING_RATE:g}, weight decay {WEIGHT_DECAY:g}; EMA {EMA_DECAY:g}, patience {PATIENCE}",
    flush=True,
)
print(
    f"Three-step attached histories; seven denoising evaluations; AR(1) tau {ATMOSPHERE_TAU}/{OCEAN_TAU} months. Target-month log(ppm / 280) CO2 FiLM; no jitter or dropout.",
    flush=True,
)
print(
    "Shared AR(1) corruption/history noise in training and validation. Fresh training draws; fixed validation seeds. Reports are unscaled v-MSE, with 0.01 backpropagation multiplier.",
    flush=True,
)

try:
    for epoch in range(progress.epoch + 1, EPOCHS + 1):
        check_time_limit(deadline)
        if progress.stale_epochs >= PATIENCE:
            break
        started = perf_counter()
        model.train()
        loader = DataLoader(
            training_data,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(SEED + epoch),
        )
        sums = torch.zeros(2, ROLLOUT_STEPS, device=device)
        count = 0
        for a, o, calendar, co2 in loader:
            check_time_limit(deadline)
            optimizer.zero_grad(set_to_none=True)
            loss = rollout_loss(
                model,
                a.to(device),
                o.to(device),
                calendar.to(device),
                co2=co2.to(device),
                loss_weight=LOSS_WEIGHT,
                detach_history=DETACH_HISTORY,
                match_rollout_noise=MATCH_ROLLOUT_NOISE,
            )
            if not torch.isfinite(loss.total):
                raise FloatingPointError("Nonfinite training loss")
            loss.total.backward()
            optimizer.step()
            progress.optimizer_steps += 1
            ema.update(model, progress.optimizer_steps)
            sums += len(a) * torch.stack(
                (loss.atmosphere.detach(), loss.ocean.detach())
            )
            count += len(a)
        train_loss = DiffusionLoss(sums[0] / count, sums[1] / count, LOSS_WEIGHT)
        model.eval()
        sums = torch.zeros(2, ROLLOUT_STEPS, device=device)
        count = 0
        with ema.applied(model), torch.no_grad():
            for seed in VALIDATION_SEEDS:
                with fixed_rng(seed, device):
                    for a, o, calendar, co2 in validation_loader:
                        check_time_limit(deadline)
                        loss = rollout_loss(
                            model,
                            a.to(device),
                            o.to(device),
                            calendar.to(device),
                            co2=co2.to(device),
                            loss_weight=LOSS_WEIGHT,
                            match_rollout_noise=MATCH_ROLLOUT_NOISE,
                        )
                        sums += len(a) * torch.stack((loss.atmosphere, loss.ocean))
                        count += len(a)
        val_loss = DiffusionLoss(sums[0] / count, sums[1] / count, LOSS_WEIGHT)
        score = float(val_loss.transition)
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
        seconds = perf_counter() - started
        add_diffusion_history(progress, train_loss, val_loss, seconds)
        save_training_progress(directory, model, optimizer, ema, progress)
        print(
            f"Epoch {epoch:04d} | train {float(train_loss.transition):.6f} validation {score:.6f} | {seconds:.1f} s/epoch | stale {progress.stale_epochs}/{PATIENCE}",
            flush=True,
        )
except TrainingTimeLimit:
    print(
        "Interrupted: rerun this command to resume latest.pt; no completed model was selected.",
        flush=True,
    )
    lock.close()
    raise SystemExit(75)
selected_epoch = select_best_weights(directory, model)
print(
    f"Completed VAE two-block factorized-FiLM DiT: selected epoch {selected_epoch}, last epoch {progress.epoch}",
    flush=True,
)
prepare_transition_run(SOURCE_RUN, RUN_DIR)
lock.close()
if device.type == "mps":
    torch.mps.empty_cache()
elif device.type == "cuda":
    torch.cuda.empty_cache()
