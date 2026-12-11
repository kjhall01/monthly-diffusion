"""Only experiment inputs vary; architecture and scientific defaults stay in drivers."""

import argparse
from pathlib import Path
from monthly_diffusion.loading import default_device


def training_arguments(description, *, autoencoders=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default=str(default_device()))
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--walltime-hours", type=float, default=4.0)
    if autoencoders:
        parser.add_argument(
            "--data",
            type=Path,
            required=True,
            help="One canonical E3SM member NetCDF/Zarr",
        )
        parser.add_argument("--co2", type=Path, required=True)
        parser.add_argument(
            "--train",
            nargs=2,
            default=["1966-01", "2006-12"],
            metavar=("FIRST", "LAST"),
        )
        parser.add_argument(
            "--validation",
            nargs=2,
            default=["1958-01", "1965-12"],
            metavar=("FIRST", "LAST"),
        )
        parser.add_argument(
            "--stream",
            action="store_true",
            help="Read and preprocess each sample lazily instead of caching CPU tensors for one component",
        )
    else:
        parser.add_argument("--ae-run", type=Path, required=True)
        parser.add_argument(
            "--co2",
            type=Path,
            help="Override relocated forcing path (values must match fitted AE forcing)",
        )
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1 or not 0 < args.walltime_hours < float("inf"):
        parser.error("Epoch/thread counts and walltime must be positive")
    return args
