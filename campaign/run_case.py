"""One independently resumable case, using the four tested experiment drivers."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from common import (
    ROOT,
    atomic_json,
    case_complete,
    case_identity,
    case_path,
    exclusive_lock,
    file_stamp,
    immutable_json,
    read_json,
    receipt_valid,
    rollout_command,
    rollout_specs,
    save_receipt,
    training_command,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--case", required=True)
parser.add_argument("--deadline", type=float, required=True)
parser.add_argument("--attempt", required=True)
parser.add_argument("--gpu", required=True)
parser.add_argument("--cpus", required=True)
args = parser.parse_args()
plan = read_json(args.plan)
site = plan["site"]
case = next(c for c in plan["cases"] if c["case_id"] == args.case)
directory = case_path(plan, case)
identity = case_identity(plan, case)
os.sched_setaffinity(0, {int(c) for c in args.cpus.split(",")})
directory.mkdir(parents=True, exist_ok=True)
interrupted = False
child = None
stage = "starting"


def request_stop(signum, frame):
    global interrupted
    interrupted = True
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGTERM)


for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
    signal.signal(sig, request_stop)


def remaining_hours():
    remaining = args.deadline - time.time()
    if interrupted or remaining <= 0:
        raise SystemExit(75)
    return remaining / 3600


def execute(command, lock):
    global child
    remaining_hours()
    started = time.time()
    status = dict(
        state="running",
        stage=stage,
        attempt=args.attempt,
        started=started,
        gpu=args.gpu,
        cpus=args.cpus,
        command=command,
    )
    atomic_json(directory / "status.json", status)
    print(f"{stage}: {' '.join(command)}", flush=True)
    log_directory = directory / "logs" / args.attempt
    log_directory.mkdir(parents=True, exist_ok=True)
    script = Path(command[2]).stem
    log_path = log_directory / f"{stage.replace('/', '_')}__{script}.log"
    with log_path.open("a") as log:
        # The child retains the case lock even if this supervisor is killed.
        # It inherits our process group so the node can terminate the whole case.
        child = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
        )
        code = child.wait()
    child = None
    status.update(exit_code=code, seconds=time.time() - started, log=str(log_path))
    status["state"] = (
        "interrupted"
        if interrupted or code == 75
        else ("stage complete" if code == 0 else "failed")
    )
    atomic_json(log_path.with_suffix(".json"), status)
    atomic_json(directory / "status.json", status)
    if interrupted or code == 75:
        raise SystemExit(75)
    if code != 0:
        raise RuntimeError(f"{stage} exited {code}; see {log_path}")


with exclusive_lock(directory / "case.lock") as lock:
    immutable_json(
        directory / "identity.json",
        dict(identity=identity, case=case, protocol_sha256=plan["protocol_sha256"]),
    )
    immutable_json(directory / "evaluation.json", rollout_specs(site))
    atomic_json(
        directory / "attempts" / f"{args.attempt}.json",
        dict(
            revision=plan["revision"],
            code=plan["code"],
            site=site,
            case=case,
            plan=str(args.plan),
            gpu=args.gpu,
            cpus=args.cpus,
            python=sys.executable,
            deadline=args.deadline,
            pbs_job=os.environ.get("PBS_JOBID"),
            array_index=os.environ.get("PBS_ARRAY_INDEX", "0"),
        ),
    )
    try:
        # Detect relocated or replaced input data before resuming any fit.
        for source in [*plan["inputs"].values(), plan["co2"]]:
            if file_stamp(source["path"]) != {
                k: source[k] for k in ("bytes", "mtime_ns")
            }:
                raise ValueError(
                    f"Input file changed since submission: {source['path']}"
                )
        if case_complete(plan, case):
            print("Already verified complete", flush=True)
            raise SystemExit(0)
        verify = [
            sys.executable,
            "-u",
            str(ROOT / "campaign/verify.py"),
            "--plan",
            str(args.plan),
            "--case",
            args.case,
        ]
        stage = "environment"
        execute(verify + ["--stage", stage], lock)
        receipts = []
        for stage in ("autoencoders", "calibration", "diffusion"):
            receipt = directory / "verified" / f"{stage}.json"
            receipts.append(str(receipt.relative_to(directory)))
            if receipt_valid(receipt, directory, identity):
                print(f"Keeping verified {stage}", flush=True)
                continue
            execute(
                training_command(stage, case, site, directory, remaining_hours()), lock
            )
            execute(verify + ["--stage", stage], lock)
        for spec in rollout_specs(site):
            stage = f"rollout/{spec['name']}"
            receipt = directory / "rollouts" / spec["name"] / "verified.json"
            receipts.append(str(receipt.relative_to(directory)))
            if receipt_valid(receipt, directory, identity):
                continue
            execute(rollout_command(spec, site, directory, remaining_hours()), lock)
            execute(verify + ["--stage", "rollout", "--rollout", spec["name"]], lock)
        stage = "completion"
        remaining_hours()
        if not all(receipt_valid(directory / r, directory, identity) for r in receipts):
            raise RuntimeError("A verified stage changed before completion")
        save_receipt(
            directory / "complete.json",
            directory,
            identity,
            [directory / r for r in receipts]
            + [directory / "identity.json", directory / "evaluation.json"],
            dict(receipts=receipts, trajectories=64),
        )
        atomic_json(
            directory / "status.json",
            dict(state="complete", stage=stage, exit_code=0, attempt=args.attempt),
        )
        print(f"Verified complete: {args.case}", flush=True)
    except SystemExit as exc:
        if exc.code == 75:
            atomic_json(
                directory / "status.json",
                dict(
                    state="interrupted", stage=stage, exit_code=75, attempt=args.attempt
                ),
            )
        raise
    except Exception:
        atomic_json(
            directory / "status.json",
            dict(
                state="failed",
                stage=stage,
                exit_code=1,
                attempt=args.attempt,
                error=traceback.format_exc(),
            ),
        )
        raise
