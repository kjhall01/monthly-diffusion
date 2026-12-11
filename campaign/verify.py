"""Verify one completed stage and write its content-hashed receipt."""

import argparse
from pathlib import Path
import sys

from common import (
    ROOT,
    TRANSITION,
    case_identity,
    case_path,
    member_file,
    read_json,
    rollout_specs,
    save_receipt,
)

sys.path.insert(0, str(ROOT))
import torch
import monthly_diffusion
from monthly_diffusion.data import open_co2
from checks import verify_archive, verify_calibration, verify_training

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--case", required=True)
parser.add_argument(
    "--stage",
    choices=("environment", "autoencoders", "calibration", "diffusion", "rollout"),
    required=True,
)
parser.add_argument("--rollout")
args = parser.parse_args()
plan = read_json(args.plan)
site = plan["site"]
case = next(c for c in plan["cases"] if c["case_id"] == args.case)
directory = case_path(plan, case)
ae = directory / "ae"
torch.set_num_threads(site["threads_per_case"])
if args.stage == "environment":
    if Path(monthly_diffusion.__file__).resolve().parent != ROOT / "monthly_diffusion":
        raise RuntimeError("Wrong package checkout")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each case must see exactly one allocated CUDA GPU")
    torch.ones(1, device="cuda").sum().item()
    print(
        f"Python: {sys.executable}; torch {torch.__version__}; CUDA {torch.version.cuda}; GPU {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    raise SystemExit(0)
baseline = read_json(ROOT / "provenance/baseline.json")
receipt = directory / "verified" / f"{args.stage}.json"
if args.stage == "autoencoders":
    files, details = verify_training(ae, case, baseline)
elif args.stage == "calibration":
    files, details = verify_calibration(ae)
elif args.stage == "diffusion":
    files, details = verify_training(ae / TRANSITION, case, baseline, diffusion=True)
else:
    spec = next(s for s in rollout_specs(site) if s["name"] == args.rollout)
    archive = directory / "rollouts" / spec["name"]
    forcing = open_co2(site["co2_file"])
    files, details = verify_archive(
        ae / TRANSITION, archive, spec, member_file(site, spec["member"]), forcing
    )
    forcing.close()
    receipt = archive / "verified.json"
save_receipt(receipt, directory, case_identity(plan, case), files, details)
print(f"Verified {args.stage}: {details}", flush=True)
