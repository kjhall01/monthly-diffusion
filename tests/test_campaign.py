"""PBS planning is tested off-cluster; scientific drivers use a small real fixture."""

import copy
from pathlib import Path
import subprocess
import sys

import pytest

from campaign import common
from campaign.checks import (
    verify_archive,
    verify_calibration,
    verify_decoded_chunk,
    verify_selection,
    verify_training,
)
from monthly_diffusion.checkpoints import atomic_save, load_checkpoint


def test_manifest_and_paired_evaluation():
    cases = common.read_manifest(common.ROOT / "campaign/manifest.csv")
    assert len(cases) == len({c["case_id"] for c in cases}) == 40
    assert [len(g) for g in common.groups(cases)] == [4] * 10
    assert [c for g in common.groups(cases) for c in g] == cases
    for case in cases:
        assert case["train_end"] - case["train_start"] + 1 == 41
        assert case["validation_end"] - case["validation_start"] + 1 == 8
        assert case["test_end"] - case["test_start"] + 1 == 8
        assert (
            case["validation_end"]
            < case["train_start"]
            <= case["train_end"]
            < case["test_start"]
        )
    site = common.read_site(common.ROOT / "campaign/site.toml")
    specs = common.rollout_specs(site)
    assert len(specs) == len({s["name"] for s in specs}) == 64
    assert {s["member"] for s in specs} == set(common.EVALUATION_MEMBERS)
    assert not {c["member"] for c in cases} & {s["member"] for s in specs}
    assert {s["months"] for s in specs} == {3010, 610}
    assert len({s["seed"] for s in specs if s["start_year"] == 1850}) == 32
    assert [s["seed"] for s in specs[:32]] == [s["seed"] for s in specs[32:]]
    assert all(s["first_month"].endswith("-03") for s in specs)
    for count in range(1, 41):
        packed = common.groups(cases[:count])
        assert [c for group in packed for c in group] == cases[:count]
        assert len(packed[-1]) == (count - 1) % 4 + 1


def test_commands_preserve_splits_seeds_and_explicit_walltime(tmp_path):
    case = common.make_cases()[0]
    site = common.read_site(common.ROOT / "campaign/site.toml")
    command = common.training_command("autoencoders", case, site, tmp_path, 11.8)
    assert command[command.index("--walltime-hours") + 1] == "11.8"
    assert command[command.index("--train") + 1 : command.index("--train") + 3] == [
        "1858-01",
        "1898-12",
    ]
    assert command[
        command.index("--validation") + 1 : command.index("--validation") + 3
    ] == ["1850-01", "1857-12"]
    for spec in common.rollout_specs(site):
        rollout = common.rollout_command(spec, site, tmp_path, 1.2)
        assert rollout[rollout.index("--seed") + 1] == str(spec["seed"])
        assert rollout[rollout.index("--members") + 1] == "1"
        assert "--constant-co2" not in rollout
    qsub = common.qsub_command(tmp_path, site, 10)
    assert qsub[qsub.index("-J") + 1] == "0-9%2"
    assert "select=1:ncpus=64:ngpus=4:mem=400GB" in qsub
    assert "-J" not in common.qsub_command(tmp_path, site, 1)
    pbs = tmp_path / "array.pbs"
    pbs.write_text(common.pbs_script(tmp_path, site))
    subprocess.run(["bash", "-n", str(pbs)], check=True)


def test_frozen_retry_list_receipts_and_partial_node(tmp_path, monkeypatch):
    site = common.read_site(common.ROOT / "campaign/site.toml")
    site.update(
        account="P12345678",
        output_root=str(tmp_path / "campaign"),
        member_template=str(tmp_path / "{member}.nc"),
        co2_file=str(tmp_path / "co2.nc"),
    )
    for member in range(1, 22):
        (tmp_path / f"r{member}i1p1f1.nc").write_bytes(b"fixture input")
    Path(site["co2_file"]).write_bytes(b"fixture forcing")
    manifest = common.ROOT / "campaign/manifest.csv"
    cases = common.read_manifest(manifest)
    submission = common.prepare_submission(site, cases, manifest)
    original = common.read_json(submission / "plan.json")
    for relative, expected in original["code"].items():
        assert common.digest(submission / "code" / relative) == expected
    # Thirty-five successes leave one full and one partial node on retry.
    for case in cases[:35]:
        directory = common.case_path(original, case)
        directory.mkdir(parents=True)
        artifact = directory / "result.pt"
        artifact.write_bytes(b"verified fixture result")
        identity = common.case_identity(original, case)
        receipt = directory / "verified/stage.json"
        common.save_receipt(receipt, directory, identity, [artifact], {})
        common.save_receipt(
            directory / "complete.json",
            directory,
            identity,
            [receipt],
            dict(receipts=["verified/stage.json"]),
        )
        assert common.case_complete(original, case)
    retry = common.prepare_submission(site, cases, manifest, retry=True)
    retried = common.read_json(retry / "plan.json")
    assert list(map(len, retried["groups"])) == [4, 1]
    assert sum(retried["groups"], []) == [c["case_id"] for c in cases[35:]]
    assert (
        common.read_json(submission / "plan.json") == original
    )  # Old mapping is frozen.
    artifact = common.case_path(original, cases[0]) / "result.pt"
    artifact.write_bytes(b"corrupted")
    assert not common.case_complete(original, cases[0])
    with common.exclusive_lock(tmp_path / "case.lock"):
        with pytest.raises(RuntimeError, match="Already running"):
            with common.exclusive_lock(tmp_path / "case.lock"):
                pass
    changed = dict(site, rollout_noise_seeds=[1, 2])
    with pytest.raises(ValueError, match="Identity changed"):
        common.prepare_submission(changed, cases, manifest, retry=True)


@pytest.mark.parametrize("interrupt", [False, True])
def test_node_gpu_binding_and_independent_failure(tmp_path, interrupt):
    """Exercise the real supervisor with fake GPU discovery and tiny case workers."""
    import os
    import shutil

    code = tmp_path / "code"
    (code / "campaign").mkdir(parents=True)
    for name in ("common.py", "run_node.py"):
        shutil.copyfile(common.ROOT / "campaign" / name, code / "campaign" / name)
    (code / "monthly_diffusion").mkdir()
    (code / "monthly_diffusion/__init__.py").write_text("")
    (code / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "__version__ = 'fixture'\n"
        "version = SimpleNamespace(cuda='fixture')\n"
        "cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 4, "
        "get_device_name=lambda i: 'fixture GPU '+str(i))\n"
    )
    (code / "xarray.py").write_text("__version__ = 'fixture'\n")
    # macOS lacks sched_getaffinity. This test-only startup shim supplies a fake allocation.
    (code / "sitecustomize.py").write_text(
        "import os\nos.sched_getaffinity = lambda pid: set(range(64))\n"
    )
    (code / "campaign/run_case.py").write_text(
        "import json, os, pathlib, signal, sys, time\n"
        "args = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
        "signal.signal(signal.SIGTERM, lambda *args: sys.exit(75))\n"
        "pathlib.Path(args['--plan']).with_name(args['--case']+'.json').write_text(json.dumps("
        "{'gpu': os.environ['CUDA_VISIBLE_DEVICES'], 'threads': os.environ['OMP_NUM_THREADS'], 'cpus': args['--cpus']}))\n"
        "time.sleep(20 if os.environ.get('INTERRUPT_FIXTURE') else 0.1)\n"
        "sys.exit(7 if args['--case'] == 'case1' else 0)\n"
    )
    site = common.read_site(common.ROOT / "campaign/site.toml")
    if interrupt:
        site.update(
            walltime="00:00:05", shutdown_margin_seconds=3, termination_grace_seconds=1
        )
    plan = dict(
        site=site, groups=[[f"case{i}" for i in range(4)]], code={}, revision="fixture"
    )
    common.atomic_json(tmp_path / "plan.json", plan)
    env = dict(
        os.environ,
        PYTHONPATH=str(code),
        CUDA_VISIBLE_DEVICES="GPU-A,GPU-B,GPU-C,GPU-D",
        PBS_ARRAY_INDEX="0",
    )
    if interrupt:
        env["INTERRUPT_FIXTURE"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            str(code / "campaign/run_node.py"),
            "--plan",
            str(tmp_path / "plan.json"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assigned = [common.read_json(tmp_path / f"case{i}.json") for i in range(4)]
    assert [a["gpu"] for a in assigned] == ["GPU-A", "GPU-B", "GPU-C", "GPU-D"]
    assert [a["cpus"] for a in assigned] == [
        "0,1,2,3",
        "4,5,6,7",
        "8,9,10,11",
        "12,13,14,15",
    ]
    assert all(a["threads"] == "4" for a in assigned)
    statuses = common.read_json(next((tmp_path / "nodes").glob("*/exit_status.json")))
    assert [statuses[f"case{i}"]["exit_code"] for i in range(4)] == (
        [75] * 4 if interrupt else [0, 7, 0, 0]
    )


def test_real_driver_artifacts_and_decode_validation(
    tiny_data, tmp_path, train_small_run, run_script
):
    ae = tmp_path / "ae"
    train_small_run(tiny_data, ae)
    run = ae / common.TRANSITION
    # A walltime kill between cache and scaler commits must be repairable.
    normalizer = ae / "ocean/normalizer.pt"
    normalizer.unlink()
    before = common.digest(ae / "ocean/latents.pt")
    run_script(
        "train_autoencoders",
        RUN_DIR=ae,
        DATA=tmp_path / "state.nc",
        CO2=tmp_path / "co2.nc",
        TRAIN_PERIOD=slice("1966-01", "1968-12"),
        VALIDATION_PERIOD=slice("1969-01", "1969-12"),
        ATMOSPHERE_VARIABLES=["t2m"],
        OCEAN_VARIABLES=["sst"],
        WIDTH=8,
        MESH_LEVELS=(1, 0),
        REFINERS=(1, 1),
        EPOCHS=1,
        DEVICE="cpu",
        THREADS=1,
    )
    assert normalizer.exists() and common.digest(ae / "ocean/latents.pt") == before
    # Exercise the production verifier with the actual fixture's smaller model.
    baseline = dict(selected={})
    case = dict(
        seed=20260716,
        train_start=1966,
        train_end=1968,
        validation_start=1969,
        validation_end=1969,
    )
    for name in ("atmosphere", "ocean", f"{common.TRANSITION}/diffusion"):
        directory = ae / name
        selected = load_checkpoint(directory / "model.pt")
        reference = {k: selected[k] for k in ("parameters", "training_settings")}
        if name in ("atmosphere", "ocean"):
            pp = load_checkpoint(directory / "setup.pt")["preprocessor"]
            reference.update(
                variables=[vars(v) for v in pp.variables],
                preprocessing={
                    attr: getattr(pp, attr)
                    for attr in (
                        "centering",
                        "gridpoint_scaling",
                        "mask_constant_cells",
                        "ocean_support",
                        "co2_transform",
                        "co2_reference_ppm",
                    )
                },
            )
        baseline["selected"][name] = reference
    verify_training(ae, case, baseline)
    verify_training(run, case, baseline, diffusion=True)
    for directory in (ae / "atmosphere", ae / "ocean", run / "diffusion"):
        assert verify_selection(directory)["stopped_by"] == "epoch budget"
    files, calibrated = verify_calibration(ae)
    assert all(p.exists() for p in files)
    assert all(record["tau_months"] > 0 for record in calibrated.values())
    # Reject a model incorrectly finalized by a walltime cutoff.
    latest_path = ae / "atmosphere/latest.pt"
    latest = load_checkpoint(latest_path)
    incomplete = copy.deepcopy(latest)
    incomplete["settings"]["epochs"] = 1000
    incomplete["stale"] = 0
    atomic_save(incomplete, latest_path)
    with pytest.raises(ValueError, match="Premature"):
        verify_selection(ae / "atmosphere")
    atomic_save(latest, latest_path)
    archive = tmp_path / "rollout"
    spec = dict(first_month="1967-03", months=14, seed=41, start_year=1967)
    run_script(
        "generate_rollout",
        RUN=run,
        OUTPUT=archive,
        FIRST_MONTH=spec["first_month"],
        MONTHS=14,
        MEMBERS=1,
        SEED=41,
        DEVICE="cpu",
        THREADS=1,
        SAMPLER_TIMESTEPS=(999, 500, 0),
    )
    files, details = verify_archive(
        run,
        archive,
        spec,
        tmp_path / "state.nc",
        tiny_data[3],
        device="cpu",
        timesteps=(999, 500, 0),
    )
    assert details["sample_decode"]["dates"] == ["1968-03", "1968-04"]
    assert details["sample_decode"]["dimensions"]["member"] == 1
    for component in ("atmosphere", "ocean"):
        (ae / component / "latents.pt").unlink()
    saved = load_checkpoint(archive / "chunk-00001.pt")
    assert verify_decoded_chunk(run, saved, device="cpu") == details["sample_decode"]
    # Dates and exact restart histories are checked, not just file existence.
    saved["restart"]["history"][0].add_(1)
    atomic_save(saved, archive / "chunk-00001.pt")
    with pytest.raises(AssertionError):
        verify_archive(
            run,
            archive,
            spec,
            tmp_path / "state.nc",
            tiny_data[3],
            device="cpu",
            timesteps=(999, 500, 0),
        )
