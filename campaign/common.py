"""Campaign files and commands; all scientific training stays in scripts/."""

import contextlib
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
import uuid

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "c73f3b7424ed368c625cf91fe47f67b3ad124ee6"
ERAS = (
    ("early_historical", 1850, 1857, 1858, 1898, 1899, 1906),
    ("early_20th_century", 1900, 1907, 1908, 1948, 1949, 1956),
    ("reanalysis_matched", 1958, 1965, 1966, 2006, 2007, 2014),
    ("late_ssp370", 2042, 2049, 2050, 2090, 2091, 2098),
)
FIELDS = (
    "case_id",
    "era",
    "member",
    "seed",
    "validation_start",
    "validation_end",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
)
EVALUATION_MEMBERS = [f"r{i}i1p1f1" for i in range(6, 22)]
TRANSITION = "transition_factorized_2blocks"


def make_cases(seeds=(20260716, 20260717)):
    if len(set(seeds)) != 2 or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(
            "Exactly two distinct training seeds in [0, 2**32) are required"
        )
    return [
        dict(
            zip(
                FIELDS,
                (f"{era}_r{member}_s{seed}", era, f"r{member}i1p1f1", seed, *years),
            )
        )
        for era, *years in ERAS
        for member in range(1, 6)
        for seed in seeds
    ]


def write_manifest(path, seeds):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(make_cases(seeds))


def read_manifest(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"Expected manifest columns: {FIELDS}")
        rows = list(reader)
    for row in rows:
        for key in FIELDS[3:]:
            row[key] = int(row[key])
    seeds = sorted({row["seed"] for row in rows})
    expected = make_cases(seeds)
    if len(rows) != 40 or {json.dumps(r, sort_keys=True) for r in rows} != {
        json.dumps(r, sort_keys=True) for r in expected
    }:
        raise ValueError(
            "Manifest must contain exactly the 40 unique era/member/seed cases"
        )
    return rows


def groups(cases):
    return [cases[i : i + 4] for i in range(0, len(cases), 4)]


def walltime_seconds(value):
    hours, minutes, seconds = map(int, value.split(":"))
    if not (
        0 <= minutes < 60
        and 0 <= seconds < 60
        and 0 < hours * 3600 + minutes * 60 + seconds <= 43200
    ):
        raise ValueError("Derecho main walltime must be positive and at most 12:00:00")
    return hours * 3600 + minutes * 60 + seconds


def read_site(path):
    with Path(path).open("rb") as stream:
        site = tomllib.load(stream)
    seconds = walltime_seconds(site["walltime"])
    if not 1 <= site["max_concurrent_nodes"] <= 10:
        raise ValueError("max_concurrent_nodes must be 1..10")
    if not 1 <= site["threads_per_case"] <= 16:
        raise ValueError("threads_per_case must be 1..16 on a 64-CPU node")
    if (
        not 0
        < site["termination_grace_seconds"]
        < site["shutdown_margin_seconds"]
        < seconds
    ):
        raise ValueError("Require 0 < termination grace < shutdown margin < walltime")
    seeds = site["rollout_noise_seeds"]
    if len(set(seeds)) != 2 or any(
        not isinstance(s, int) or not 0 <= s < 2**32 for s in seeds
    ):
        raise ValueError("Provide two distinct rollout-noise seeds in [0, 2**32)")
    if (
        not Path(site["output_root"]).is_absolute()
        or not Path(site["co2_file"]).is_absolute()
    ):
        raise ValueError("Use absolute persistent output and CO2 paths")
    return site


def member_file(site, member):
    path = Path(
        site.get("member_files", {}).get(
            member, site["member_template"].format(member=member)
        )
    )
    if not path.is_absolute():
        raise ValueError("Use absolute member paths")
    return path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


@contextlib.contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Already running: {path}") from exc
        yield stream


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Identity changed: {path}; use a NEW output_root")
    else:
        atomic_json(path, value)


def file_stamp(path):
    stat = Path(path).stat()
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def receipt_valid(path, base, identity):
    """Fast status/retry check of a receipt created by full content verification.

    Hashes are recorded at verification time; size/mtime detect subsequent edits
    without reading every rollout tensor on the login node.
    """
    try:
        receipt = read_json(path)
        return (
            receipt["identity"] == identity
            and bool(receipt["files"])
            and all(
                file_stamp(Path(base) / name)
                == {k: saved[k] for k in ("bytes", "mtime_ns")}
                for name, saved in receipt["files"].items()
            )
        )
    except (OSError, ValueError, KeyError):
        return False


def save_receipt(path, base, identity, files, details):
    records = {
        str(Path(f).relative_to(base)): dict(**file_stamp(f), sha256=digest(f))
        for f in files
    }
    atomic_json(
        path,
        dict(
            identity=identity, files=records, details=details, verified_at=time.time()
        ),
    )


def case_path(plan, case):
    return Path(plan["site"]["output_root"]) / "cases" / case["case_id"]


def case_identity(plan, case):
    return json_digest(dict(protocol=plan["protocol_sha256"], case=case))


def case_complete(plan, case):
    directory = case_path(plan, case)
    marker = directory / "complete.json"
    if not receipt_valid(marker, directory, case_identity(plan, case)):
        return False
    # Completion depends on every stage receipt and its checked artifacts.
    return all(
        receipt_valid(directory / name, directory, case_identity(plan, case))
        for name in read_json(marker)["details"]["receipts"]
    )


def rollout_specs(site):
    return [
        dict(
            start_year=year,
            first_month=f"{year}-03",
            months=(2100 - year) * 12 + 10,
            member=member,
            noise_base_seed=base_seed,
            seed=int(json_digest([base_seed, member])[:8], 16),
            name=f"from_{year}/{member}/noise_{base_seed}",
        )
        for year in (1850, 2050)
        for member in EVALUATION_MEMBERS
        for base_seed in site["rollout_noise_seeds"]
    ]


def training_command(stage, case, site, directory, hours, *, python=None):
    """Explicit remaining walltime overrides the drivers' four-hour default."""
    python = python or sys.executable
    ae = Path(directory) / "ae"
    if stage == "calibration":
        return [
            python,
            "-u",
            str(ROOT / "scripts/calibrate_noise.py"),
            "--run",
            str(ae),
        ]
    command = [
        python,
        "-u",
        str(
            ROOT
            / "scripts"
            / (
                "train_autoencoders.py"
                if stage == "autoencoders"
                else "train_diffusion.py"
            )
        ),
        "--device",
        "cuda",
        "--threads",
        str(site["threads_per_case"]),
        "--seed",
        str(case["seed"]),
        "--epochs",
        "1000",
        "--walltime-hours",
        str(hours),
    ]
    if stage == "autoencoders":
        command += [
            "--run",
            str(ae),
            "--data",
            str(member_file(site, case["member"])),
            "--co2",
            site["co2_file"],
            "--train",
            f"{case['train_start']}-01",
            f"{case['train_end']}-12",
            "--validation",
            f"{case['validation_start']}-01",
            f"{case['validation_end']}-12",
        ]
    elif stage == "diffusion":
        command += [
            "--run",
            str(ae / TRANSITION),
            "--ae-run",
            str(ae),
            "--co2",
            site["co2_file"],
        ]
    else:
        raise ValueError(stage)
    return command


def rollout_command(spec, site, directory, hours, *, python=None):
    return [
        python or sys.executable,
        "-u",
        str(ROOT / "scripts/generate_rollout.py"),
        "--run",
        str(Path(directory) / "ae" / TRANSITION),
        "--output",
        str(Path(directory) / "rollouts" / spec["name"]),
        "--data",
        str(member_file(site, spec["member"])),
        "--co2",
        site["co2_file"],
        "--start",
        spec["first_month"],
        "--months",
        str(spec["months"]),
        "--members",
        "1",
        "--seed",
        str(spec["seed"]),
        "--device",
        "cuda",
        "--threads",
        str(site["threads_per_case"]),
        "--walltime-hours",
        str(hours),
    ]


def source_files(root=ROOT):
    paths = []
    for folder in ("monthly_diffusion", "scripts", "campaign"):
        paths += list((root / folder).rglob("*.py"))
    paths += [
        root / name
        for name in ("provenance/baseline.json", "environment.yml", "pyproject.toml")
    ]
    return {str(path.relative_to(root)): digest(path) for path in sorted(paths)}


def prepare_submission(site, cases, manifest, *, retry=False):
    """Freeze source, inputs and row packing before qsub; never rely on a live checkout."""
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", site["account"])
        or site["account"] == "SET_YOUR_PBS_ACCOUNT"
    ):
        raise ValueError("Set your PBS account in campaign/site.toml")
    inputs = {
        m: dict(path=str(member_file(site, m)), **file_stamp(member_file(site, m)))
        for m in [f"r{i}i1p1f1" for i in range(1, 22)]
    }
    if len({Path(record["path"]).resolve() for record in inputs.values()}) != 21:
        raise ValueError(
            "All 21 members need distinct input files; held-out paths cannot alias training members"
        )
    co2 = Path(site["co2_file"])
    code = source_files()
    protocol = dict(
        reference=REFERENCE,
        code=code,
        cases=cases,
        members=inputs,
        co2=dict(path=str(co2), **file_stamp(co2), sha256=digest(co2)),
        evaluation=rollout_specs(site),
    )
    root = Path(site["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(root / "submission.lock"):
        protocol_path = root / "protocol.json"
        if retry and not protocol_path.exists():
            raise ValueError("No existing campaign; use submit first")
        immutable_json(protocol_path, protocol)
        plan = dict(
            site=site,
            cases=cases,
            protocol_sha256=json_digest(protocol),
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            working_tree=subprocess.check_output(
                ["git", "status", "--short"], cwd=ROOT, text=True
            ),
            code=code,
            inputs=inputs,
            co2=protocol["co2"],
            reference=REFERENCE,
        )
        selected = [c for c in cases if not case_complete(plan, c)]
        if not retry and len(selected) != 40:
            raise ValueError(
                "Existing completed cases; use retry to preserve successful siblings"
            )
        if not selected:
            return None
        submission = (
            root
            / "submissions"
            / (time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8])
        )
        submission.mkdir(parents=True)
        for relative in code:
            target = submission / "code" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
            if digest(target) != code[relative]:
                raise RuntimeError("Source changed during snapshot; retry submission")
        shutil.copyfile(manifest, submission / "manifest.csv")
        plan["groups"] = [[c["case_id"] for c in g] for g in groups(selected)]
        atomic_json(submission / "plan.json", plan)
        (submission / "array.pbs").write_text(pbs_script(submission, site))
        atomic_json(root / "latest_submission.json", dict(path=str(submission)))
        return submission


def pbs_script(submission, site):
    # qsub carries the resource requests; the file is also inspectable before submission.
    activation = "\n".join(site["environment"])
    code = Path(submission) / "code"
    return f"""#!/bin/bash -l
set -euo pipefail
{activation}
cd {shlex.quote(str(code))}
exec {shlex.quote(site['python'])} -u campaign/run_node.py --plan {shlex.quote(str(Path(submission) / 'plan.json'))}
"""


def qsub_command(submission, site, count):
    command = [
        "qsub",
        "-A",
        site["account"],
        "-q",
        "main",
        "-N",
        "md-sensitivity",
        "-r",
        "y",
        "-l",
        "select=1:ncpus=64:ngpus=4:mem=400GB",
        "-l",
        "place=excl",
        "-l",
        f"walltime={site['walltime']}",
        "-j",
        "oe",
        "-o",
        str(submission),
    ]
    # PBS rejects single-element arrays. A retry of <=4 cases is one ordinary job.
    if count > 1:
        command += ["-J", f"0-{count - 1}%{min(count, site['max_concurrent_nodes'])}"]
    return command + [str(Path(submission) / "array.pbs")]
