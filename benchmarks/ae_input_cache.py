"""Measure repeated monthly preprocessing versus a one-time CPU tensor cache.

Uses a completed AE's fitted preprocessing and physical member file. It never
writes to the source run. Input-pass timing includes batch collation, but no
model execution; optional matched training-batch timing includes forward,
backward, AdamW, EMA and physical RMSE. It is not a full epoch speed estimate.
"""

# ruff: noqa: E402 -- use the checked-out package and driver helpers below.

import argparse
import gc
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np
import torch
from torch.utils.data import DataLoader

from monthly_diffusion.checkpoints import file_digest, load_checkpoint, read_run
from monthly_diffusion.data import (
    ComponentStates,
    open_co2,
    open_state_dataset,
    select_period,
)
from monthly_diffusion.loading import load_autoencoder
from monthly_diffusion.losses import reconstruction_mse, standard_normal_kl
from _support.ema import EMA
from _support.metrics import AEMetrics


def input_pass(datasets):
    started = perf_counter()
    for split, dataset in enumerate(datasets):
        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=split == 0,
            generator=torch.Generator().manual_seed(20260717),
        )
        for batch in loader:
            pass
    return perf_counter() - started


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def train_batches(model, initial, dataset, latitudes, count):
    device = next(model.parameters()).device
    model.load_state_dict(initial)
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4, eps=1e-6
    )
    ema = EMA(model, 0.995)
    metrics = AEMetrics(len(model.preprocessor.variables))
    torch.manual_seed(20260716)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        generator=torch.Generator().manual_seed(20260717),
    )
    sync(device)
    started = perf_counter()
    for step, (state, physical, month, ppm) in enumerate(loader, 1):
        state, month, ppm = state.to(device), month.to(device), ppm.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction, mean, log_variance = model.sample_reconstruction(state, month, ppm)
        mse = reconstruction_mse(prediction, state, latitudes)
        kl = standard_normal_kl(mean, log_variance)
        loss = mse.mean() + 0.01 * kl
        loss.backward()
        optimizer.step()
        ema.update(model, step)
        physical_mse = reconstruction_mse(
            model.to_physical(prediction.detach()), physical.to(device), latitudes
        )
        metrics.add(len(state), loss, kl, mse, physical_mse)
        if step == count:
            break
    sync(device)
    return dict(
        seconds=perf_counter() - started,
        batches=step,
        loss=metrics.loss / metrics.count,
    )


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ae-run", type=Path, required=True)
parser.add_argument("--data", type=Path, help="Override a relocated physical data path")
parser.add_argument("--co2", type=Path, help="Override a relocated forcing path")
parser.add_argument(
    "--component", choices=("atmosphere", "ocean", "both"), default="both"
)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--training-batches", type=int, default=0)
parser.add_argument("--device", default="cpu")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if min(args.repeats, args.threads) < 1 or args.training_batches < 0:
    parser.error("Use positive threads/repeats and nonnegative training-batches")
torch.set_num_threads(args.threads)
record = read_run(args.ae_run)
source = open_state_dataset(args.data or record["source"]["state_zarr"])
co2 = open_co2(args.co2 or record["source"]["co2_netcdf"])
report = dict(
    platform=platform.platform(),
    torch=torch.__version__,
    threads=args.threads,
    device=args.device,
    run=str(args.ae_run.resolve()),
    training_period=record["training_period"],
    validation_period=record["validation_period"],
    batch_size=4,
    components={},
)
components = ("atmosphere", "ocean") if args.component == "both" else (args.component,)
for component in components:
    setup = load_checkpoint(args.ae_run / component / "setup.pt")
    pp = setup["preprocessor"]
    names = [v.name for v in pp.variables]
    started = perf_counter()
    fields = [
        select_period(source[names], slice(*record[split + "_period"])).load()
        for split in ("training", "validation")
    ]
    load_seconds = perf_counter() - started
    original = [ComponentStates(f, component, pp, co2) for f in fields]
    print(
        f"{component}: {list(map(len, original))} months; loaded source in {load_seconds:.2f}s",
        flush=True,
    )
    started = perf_counter()
    cached = [d.materialize() for d in original]
    preparation_seconds = perf_counter() - started
    memory = sum(t.numel() * t.element_size() for d in cached for t in d.tensors)
    print(
        f"{component}: prepared {memory / 1024**3:.3f} GiB in {preparation_seconds:.2f}s",
        flush=True,
    )
    # Compare EVERY actual monthly sample, including masks/NaNs, before timing.
    for old, new in zip(original, cached):
        for i in range(len(old)):
            torch.testing.assert_close(old[i], new[i], rtol=0, atol=0, equal_nan=True)
    result = dict(
        months=list(map(len, original)),
        grid=[fields[0].sizes[d] for d in ("lat", "lon")],
        variables=names,
        tensor_gib=memory / 1024**3,
        source_load_seconds=load_seconds,
        preparation_seconds=preparation_seconds,
        all_samples_exact=True,
        setup_sha256=file_digest(args.ae_run / component / "setup.pt"),
        model_sha256=file_digest(args.ae_run / component / "model.pt"),
        input_pass_seconds=dict(on_demand=[], precomputed=[]),
    )
    for repeat in range(args.repeats):
        # Reverse timing order on alternate repeats to limit order/cache bias.
        order = [("on_demand", original), ("precomputed", cached)]
        for label, datasets in order[:: 1 if repeat % 2 == 0 else -1]:
            seconds = input_pass(datasets)
            result["input_pass_seconds"][label].append(seconds)
            print(
                f"{component} input pass {repeat + 1} {label}: {seconds:.3f}s",
                flush=True,
            )
    medians = {k: statistics.median(v) for k, v in result["input_pass_seconds"].items()}
    result["median_input_pass_seconds"] = medians
    result["input_pass_speedup"] = medians["on_demand"] / medians["precomputed"]
    result["saved_input_seconds_per_epoch"] = (
        medians["on_demand"] - medians["precomputed"]
    )
    if args.training_batches:
        model = load_autoencoder(args.ae_run, component, device=args.device)
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        latitudes = torch.tensor(
            setup["statics"].lat.values, dtype=torch.float32, device=args.device
        )
        train_batches(
            model, initial, cached[0], latitudes, 1
        )  # Untimed kernel warm-up.
        result["training_batches"] = dict(on_demand=[], precomputed=[])
        for repeat in range(args.repeats):
            for label, datasets in [("on_demand", original), ("precomputed", cached)][
                :: 1 if repeat % 2 == 0 else -1
            ]:
                measured = train_batches(
                    model, initial, datasets[0], latitudes, args.training_batches
                )
                result["training_batches"][label].append(measured)
                print(f"{component} training batches {label}: {measured}", flush=True)
        for a, b in zip(*result["training_batches"].values()):
            np.testing.assert_array_equal(a["loss"], b["loss"])
        del model, initial, latitudes
    report["components"][component] = result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    del fields, original, cached, setup, pp, old, new, datasets, order
    gc.collect()
source.close()
co2.close()
print(f"Saved benchmark: {args.output}", flush=True)
