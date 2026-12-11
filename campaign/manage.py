"""Prepare, submit, inspect or retry the fixed 40-case sensitivity campaign."""

import argparse
from pathlib import Path
import shlex
import shutil
import subprocess

from common import (
    ROOT,
    atomic_json,
    case_complete,
    case_path,
    groups,
    prepare_submission,
    qsub_command,
    read_json,
    read_manifest,
    read_site,
    rollout_specs,
    write_manifest,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "command", choices=("dry-run", "submit", "status", "retry", "write-manifest")
)
parser.add_argument("--site", type=Path, default=ROOT / "campaign/site.toml")
parser.add_argument("--manifest", type=Path, default=ROOT / "campaign/manifest.csv")
parser.add_argument(
    "--seeds",
    type=int,
    nargs=2,
    default=[20260716, 20260717],
    help="write-manifest only",
)
parser.add_argument(
    "--prepare-only",
    action="store_true",
    help="Freeze a submission and print qsub without executing it",
)
args = parser.parse_args()
if args.command == "write-manifest":
    write_manifest(args.manifest, args.seeds)
    print(f"Wrote {args.manifest}")
    raise SystemExit(0)

site, cases = read_site(args.site), read_manifest(args.manifest)
root = Path(site["output_root"])
if args.command == "dry-run":
    for i, case in enumerate(cases):
        print(
            f"{i:02d} {case['case_id']} | validation {case['validation_start']}-{case['validation_end']} | "
            f"training {case['train_start']}-{case['train_end']} | test {case['test_start']}-{case['test_end']} | "
            f"{root / 'cases' / case['case_id']}"
        )
    for index, group in enumerate(groups(cases)):
        print(f"PBS_ARRAY_INDEX={index}: " + ", ".join(c["case_id"] for c in group))
    specs = rollout_specs(site)
    print(
        f"40 unique cases; 10 four-GPU nodes; at most {site['max_concurrent_nodes']} nodes simultaneously."
    )
    print(
        f"Per fit: {len(specs)} trajectories (r6-r21, two noise seeds per observed initial state)."
    )
    print(
        "1850 Jan/Feb -> March 1850-Dec 2100 (3010 months); 2050 Jan/Feb -> March 2050-Dec 2100 (610 months)."
    )
    print(
        "Dry-run does not require or open cluster inputs. Submission checks all 21 member files and CO2."
    )
elif args.command == "status":
    latest = root / "latest_submission.json"
    if not latest.exists():
        print("No submission prepared yet.")
        raise SystemExit(0)
    submission = Path(read_json(latest)["path"])
    plan = read_json(submission / "plan.json")
    completed = 0
    for case in plan["cases"]:
        directory = case_path(plan, case)
        status = (
            read_json(directory / "status.json")
            if (directory / "status.json").exists()
            else {}
        )
        done = case_complete(plan, case)
        completed += done
        label = "verified complete" if done else status.get("state", "pending")
        print(
            f"{case['case_id']}: {label}; stage={status.get('stage', '-')} exit={status.get('exit_code', '-')}"
        )
    print(f"{completed}/40 verified complete; latest submission {submission}")
    job = submission / "job.json"
    if job.exists():
        job_id = read_json(job)["job_id"]
        print(f"PBS status: qstat -t {shlex.quote(job_id)}")
else:
    if not args.prepare_only and shutil.which("qsub") is None:
        parser.error(
            "qsub is unavailable: run submit/retry on Derecho (or use --prepare-only)"
        )
    submission = prepare_submission(
        site, cases, args.manifest, retry=args.command == "retry"
    )
    if submission is None:
        print("All 40 cases are verified complete; nothing to submit.")
        raise SystemExit(0)
    plan = read_json(submission / "plan.json")
    for index, names in enumerate(plan["groups"]):
        print(f"PBS_ARRAY_INDEX={index}: " + ", ".join(names))
    command = qsub_command(submission, site, len(plan["groups"]))
    print(shlex.join(command), flush=True)
    if not args.prepare_only:
        job_id = subprocess.check_output(command, text=True).strip()
        atomic_json(submission / "job.json", dict(job_id=job_id, command=command))
        print(f"Submitted {job_id}; frozen plan: {submission / 'plan.json'}")
