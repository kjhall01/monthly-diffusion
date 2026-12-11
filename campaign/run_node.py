"""One PBS element: check the allocation, then supervise up to four GPU cases."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import ROOT, atomic_json, digest, read_json, walltime_seconds

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, required=True)
args = parser.parse_args()
plan = read_json(args.plan)
site = plan["site"]
index = int(os.environ.get("PBS_ARRAY_INDEX", "0"))
names = plan["groups"][index]
attempt = f"{os.environ.get('PBS_JOBID', 'manual')}_{index}_{time.time_ns()}"
directory = args.plan.parent / "nodes" / attempt
directory.mkdir(parents=True)
started = time.time()
deadline = (
    started + walltime_seconds(site["walltime"]) - site["shutdown_margin_seconds"]
)

for relative, expected in plan["code"].items():
    if digest(ROOT / relative) != expected:
        raise ValueError(f"Frozen source changed: {relative}")
sys.path.insert(0, str(ROOT))
import monthly_diffusion  # noqa: E402
import torch  # noqa: E402
import xarray  # noqa: E402

if Path(monthly_diffusion.__file__).resolve().parent != ROOT / "monthly_diffusion":
    raise RuntimeError("Python imported a different checkout")
if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
    raise RuntimeError(
        f"Expected the four allocated CUDA GPUs; found {torch.cuda.device_count()}"
    )
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
gpus = visible.split(",") if visible else [str(i) for i in range(4)]
if len(gpus) != 4 or len(set(gpus)) != 4:
    raise RuntimeError(f"Expected four distinct CUDA_VISIBLE_DEVICES: {visible}")
cpus = sorted(os.sched_getaffinity(0))
threads = site["threads_per_case"]
if len(cpus) < threads * len(names):
    raise RuntimeError(
        "Not enough allocated CPU cores for the requested per-case threads"
    )
environment = dict(
    python=sys.executable,
    torch=torch.__version__,
    cuda=torch.version.cuda,
    xarray=xarray.__version__,
    package=monthly_diffusion.__file__,
    gpu_tokens=gpus,
    gpu_names=[torch.cuda.get_device_name(i) for i in range(4)],
    revision=plan["revision"],
    deadline=deadline,
    pbs_job=os.environ.get("PBS_JOBID"),
)
atomic_json(directory / "environment.json", environment)
print(environment, flush=True)

stopping = False


def request_stop(signum, frame):
    global stopping
    stopping = True


for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
    signal.signal(sig, request_stop)

children = []
for slot, name in enumerate(names):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus[slot]
    env["PYTHONUNBUFFERED"] = "1"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = str(threads)
    assigned_cpus = cpus[slot * threads : (slot + 1) * threads]
    command = [
        sys.executable,
        "-u",
        str(ROOT / "campaign/run_case.py"),
        "--plan",
        str(args.plan),
        "--case",
        name,
        "--deadline",
        str(deadline),
        "--attempt",
        attempt,
        "--gpu",
        gpus[slot],
        "--cpus",
        ",".join(map(str, assigned_cpus)),
    ]
    log = (directory / f"{name}.log").open("w")
    process = subprocess.Popen(
        command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    log.close()
    children.append((name, process))
    print(
        f"{name}: GPU {gpus[slot]}, CPUs {assigned_cpus}, PID {process.pid}", flush=True
    )

statuses = {}
stopped_at = None
while len(statuses) < len(children):
    now = time.time()
    if (stopping or now >= deadline) and stopped_at is None:
        stopped_at = now
        for name, process in children:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
    if stopped_at is not None and now - stopped_at >= site["termination_grace_seconds"]:
        for name, process in children:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    for name, process in children:
        code = process.poll()
        if code is not None and name not in statuses:
            statuses[name] = dict(exit_code=code, finished=time.time())
            atomic_json(directory / "exit_status.json", statuses)
            print(f"{name}: exit {code}", flush=True)
    if len(statuses) < len(children):
        time.sleep(1)
raise SystemExit(0 if all(s["exit_code"] == 0 for s in statuses.values()) else 1)
