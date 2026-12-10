"""Check diffusion checkpoints against their source AEs and saved rollouts."""

import json
from pathlib import Path
import numpy as np
import torch
import xarray as xr

from monthly_diffusion.checkpoints import (
    file_digest,
    load_checkpoint,
    load_latents,
    model_identity,
)


def check_diffusion_runs(ae_run, runs):
    """Validate each selected transition and its unchanged source AE/cache files."""
    if not runs:
        raise ValueError("Supply at least one diffusion run")
    ae_run = Path(ae_run)
    selected = {}
    for name, run in runs.items():
        run = Path(run)
        source = json.loads((run / "ae_source.json").read_text())
        if Path(source["source_run"]).resolve() != ae_run.resolve():
            raise ValueError(f"{name}: diffusion used a different AE run")
        for filename, digest in source["files"].items():
            if file_digest(ae_run / filename) != digest:
                raise ValueError(f"{name}: AE input changed: {filename}")
            if not source.get("reuse_latents", True) and filename.endswith(
                "/latents.pt"
            ):
                # Coordinate experiments keep the same AEs but own new caches.
                cache = load_latents(run, filename.split("/")[0])
                if cache.get("source_latents_sha256") != digest:
                    raise ValueError(
                        f"{name}: transformed cache source changed: {filename}"
                    )
            elif file_digest(run / filename) != digest:
                raise ValueError(f"{name}: AE input changed: {filename}")
        saved = load_checkpoint(run / "diffusion/model.pt")
        if saved["setup_digest"] != file_digest(run / "diffusion/setup.pt"):
            raise ValueError(f"{name}: selected checkpoint/setup disagree")
        setup = load_checkpoint(run / "diffusion/setup.pt")
        if setup["parameters"] != saved["parameters"]:
            raise ValueError(f"{name}: selected parameters/setup disagree")
        if not source.get("reuse_latents", True) and not setup.get("ae_digests"):
            raise ValueError(f"{name}: missing training cache identities")
        for component, files in setup.get("ae_digests", {}).items():
            for filename, digest in files.items():
                if file_digest(run / component / filename) != digest:
                    raise ValueError(
                        f"{name}: diffusion training input changed: {component}/{filename}"
                    )
        selected[name] = saved
    return selected


def check_background_dits(ae_run, runs):
    """Require fixed/learned B to share inputs, initial state, scales and sampler."""
    from monthly_diffusion.diffusion import TIMESTEPS
    from .latent_memory import load_noise_calibration

    if set(runs) != {"fixed", "learned"}:
        raise ValueError("Expected fixed and learned CO2-background runs")
    selected = check_diffusion_runs(ae_run, runs)
    first = selected["fixed"]
    initial = load_checkpoint(runs["fixed"] / "diffusion/initial_weights.pt")
    for name, run in runs.items():
        saved = selected[name]
        p = saved["parameters"]
        if not (
            p.get("co2_background")
            and p["learn_co2_background"] == (name == "learned")
            and not p.get("condition_on_co2", False)
            and p["denoiser"] == "frozen_dit"
            and tuple(p.get("sampler_timesteps", TIMESTEPS)) == tuple(TIMESTEPS)
            and (p["atmosphere_tau"], p["ocean_tau"]) == load_noise_calibration(ae_run)
        ):
            raise ValueError(f"{name}: unexpected background model/sampling settings")
        for key, ignore in (
            ("parameters", {"learn_co2_background"}),
            ("training_settings", {"objective_digest"}),
        ):
            if {k: v for k, v in saved[key].items() if k not in ignore} != {
                k: v for k, v in first[key].items() if k not in ignore
            }:
                raise ValueError(f"{name}: unmatched {key}")
        objective_path = run / "diffusion/objective.json"
        if (
            file_digest(objective_path)
            != saved["training_settings"]["objective_digest"]
        ):
            raise ValueError(f"{name}: objective changed")
        objective = json.loads(objective_path.read_text())
        if (
            not objective["match_rollout_noise"]
            or objective["detach_history"]
            or objective["rollout_steps"] != 3
            or objective["additional_losses"]
            or tuple(objective["sampler_timesteps"]) != tuple(TIMESTEPS)
        ):
            raise ValueError(f"{name}: unexpected training objective")
        if (
            file_digest(run / "diffusion/background_initialization.pt")
            != objective["background_initialization_sha256"]
        ):
            raise ValueError(f"{name}: background initialization changed")
        start = load_checkpoint(run / "diffusion/initial_weights.pt")
        if start["epoch"] != 0 or initial["epoch"] != 0:
            raise ValueError("Expected epoch-zero initial weights")
        if start["model"].keys() != initial["model"].keys() or any(
            not torch.equal(start["model"][k], v) for k, v in initial["model"].items()
        ):
            raise ValueError(f"{name}: initial model/background differs")
        for component in ("atmosphere", "ocean"):
            keys = (
                ("scale", "reference_ppm", "slope")
                if name == "fixed"
                else ("scale", "reference_ppm")
            )
            for field in keys:
                key = f"{component}_background.{field}"
                if not torch.equal(saved["model"][key], start["model"][key]):
                    raise ValueError(
                        f"{name}: fixed background quantity changed: {key}"
                    )
    return selected


def check_co2_horizon_dits(ae_run, runs):
    """Match the calibrated CO2 models, allowing only horizon/loss weights to vary."""
    from .latent_memory import load_noise_calibration

    expected_steps = {"one_step": 1, "three_step": 3, "weighted": 3}
    if set(runs) != set(expected_steps):
        raise ValueError("Expected one_step, three_step and weighted runs")
    selected = check_diffusion_runs(ae_run, runs)
    baseline = selected["one_step"]
    parameters = baseline["parameters"]
    if not (
        parameters["denoiser"] == "frozen_dit"
        and parameters["condition_on_co2"]
        and parameters["co2_transform"] == "log_ratio"
        and parameters["co2_reference_ppm"] == 280
        and tuple(parameters[k] for k in ("atmosphere_tau", "ocean_tau"))
        == load_noise_calibration(ae_run)
    ):
        raise ValueError("Expected frozen-style log-CO2 DiTs with calibrated noise")
    initial = load_checkpoint(runs["one_step"] / "diffusion/initial_weights.pt")
    baseline_objective = json.loads(
        (runs["one_step"] / "diffusion/objective.json").read_text()
    )
    for name, run in runs.items():
        saved = selected[name]
        if saved["parameters"] != parameters:
            raise ValueError(f"{name}: architecture or sampler differs")
        settings = saved["training_settings"]
        if settings["rollout_steps"] != expected_steps[name]:
            raise ValueError(f"{name}: unexpected training horizon")
        ignored = {"rollout_steps", "objective_digest"}
        if {k: v for k, v in settings.items() if k not in ignored} != {
            k: v for k, v in baseline["training_settings"].items() if k not in ignored
        }:
            raise ValueError(f"{name}: optimizer/training settings differ")
        path = run / "diffusion/objective.json"
        if file_digest(path) != settings["objective_digest"]:
            raise ValueError(f"{name}: training objective changed")
        objective = json.loads(path.read_text())
        expected = dict(baseline_objective, rollout_steps=expected_steps[name])
        if name != "one_step":
            expected["training_objective"] = "attached_three_step_rollout"
        if name == "weighted":
            expected.update(
                training_objective="weighted_attached_three_step_rollout",
                step_weights=[1.0, 0.25, 0.1],
                normalized_step_weights=[w / 1.35 for w in (1.0, 0.25, 0.1)],
                selection_metric="unscaled_validation_weighted_transition",
            )
        if objective != expected:
            raise ValueError(f"{name}: objectives differ beyond horizon weighting")
        if (
            not objective["match_rollout_noise"]
            or objective["detach_history"]
            or objective["matched_window_steps"] != 3
            or objective["noise_calibration_sha256"]
            != file_digest(Path(ae_run) / "analysis/latent_memory/calibration.json")
        ):
            raise ValueError(f"{name}: changed noise calibration or training histories")
        current = load_checkpoint(run / "diffusion/initial_weights.pt")
        if (
            initial["epoch"] != 0
            or current["epoch"] != 0
            or current["model"].keys() != initial["model"].keys()
            or any(
                not torch.equal(current["model"][k], initial["model"][k])
                for k in initial["model"]
            )
        ):
            raise ValueError(f"{name}: initial DiT weights differ")
    return selected


def check_noise_timescale_dits(ae_run, runs):
    """Check a standard/calibrated pair, allowing only its AR(1) taus to differ."""
    from .latent_memory import load_noise_calibration

    if set(runs) != {"standard", "calibrated"}:
        raise ValueError("Expected standard and calibrated noise cases")
    selected = check_diffusion_runs(ae_run, runs)
    fitted = load_noise_calibration(ae_run)
    baseline = selected["standard"]
    objectives, initial = {}, {}
    for name, run in runs.items():
        saved = selected[name]
        atmosphere_tau, ocean_tau = (0.5, 6.0) if name == "standard" else fitted
        expected = dict(
            baseline["parameters"], atmosphere_tau=atmosphere_tau, ocean_tau=ocean_tau
        )
        if saved["parameters"] != expected:
            raise ValueError(
                f"{name}: architecture or noise differs from the matched design"
            )
        actual = {
            k: v
            for k, v in saved["training_settings"].items()
            if k != "objective_digest"
        }
        expected = {
            k: v
            for k, v in baseline["training_settings"].items()
            if k != "objective_digest"
        }
        if actual != expected:
            raise ValueError(
                f"{name}: training settings differ beyond noise timescales"
            )
        objective_path = Path(run) / "diffusion/objective.json"
        if (
            file_digest(objective_path)
            != saved["training_settings"]["objective_digest"]
        ):
            raise ValueError(f"{name}: training objective changed")
        objective = json.loads(objective_path.read_text())
        if not objective["match_rollout_noise"]:
            raise ValueError("Both cases must use correlated corruption/history noise")
        # An older six-month control predates calibration. Its own immutable
        # objective remains intact; the new experiment records the control hash.
        if name == "calibrated" or "noise_calibration_sha256" in objective:
            if objective["noise_calibration_sha256"] != file_digest(
                Path(ae_run) / "analysis/latent_memory/calibration.json"
            ):
                raise ValueError("Noise calibration changed since training")
        objectives[name] = objective
        initial[name] = load_checkpoint(Path(run) / "diffusion/initial_weights.pt")
    standard, calibrated = objectives["standard"], objectives["calibrated"]
    if "noise_control_model_sha256" in calibrated:
        # Retrospective calibration: require the exact old objective plus only
        # new tau/provenance fields. Device is recorded separately from settings.
        expected = dict(
            standard,
            device=calibrated["device"],
            noise_case="calibrated",
            atmosphere_tau=fitted[0],
            ocean_tau=fitted[1],
            noise_control_model_sha256=file_digest(
                Path(runs["standard"]) / "diffusion/model.pt"
            ),
            noise_calibration_sha256=file_digest(
                Path(ae_run) / "analysis/latent_memory/calibration.json"
            ),
        )
    else:
        # Both cases were prepared together, with calibration metadata on each.
        expected = dict(
            standard,
            noise_case="calibrated",
            atmosphere_tau=fitted[0],
            ocean_tau=fitted[1],
        )
    if calibrated != expected:
        raise ValueError("Objectives differ beyond their noise timescales")
    a, b = initial["standard"], initial["calibrated"]
    if (
        a["epoch"] != 0
        or b["epoch"] != 0
        or a["model"].keys() != b["model"].keys()
        or any(not torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    ):
        raise ValueError("Initial DiT weights differ")
    return selected


def check_noise_matched_dits(ae_run, control, experiment):
    """Same cached AEs, initial DiT, optimizer and sampler; only loss noise changes."""
    runs = {"control": Path(control), "correlated_noise": Path(experiment)}
    selected = check_diffusion_runs(ae_run, runs)
    baseline = selected["control"]
    objectives, initial = {}, {}
    for name, run in runs.items():
        saved = selected[name]
        if saved["parameters"] != baseline["parameters"]:
            raise ValueError(f"{name}: denoiser or sampler differs from the control")
        settings = {
            k: v
            for k, v in saved["training_settings"].items()
            if k != "objective_digest"
        }
        expected = {
            k: v
            for k, v in baseline["training_settings"].items()
            if k != "objective_digest"
        }
        if settings != expected:
            raise ValueError(f"{name}: training settings differ beyond the loss noise")
        path = run / "diffusion/objective.json"
        if file_digest(path) != saved["training_settings"]["objective_digest"]:
            raise ValueError(f"{name}: objective changed since training")
        objectives[name] = json.loads(path.read_text())
        initial[name] = load_checkpoint(run / "diffusion/initial_weights.pt")
    if objectives["control"].get("match_rollout_noise", False) or not objectives[
        "correlated_noise"
    ].get("match_rollout_noise", False):
        raise ValueError(
            "Expected independent-corruption control and shared-noise experiment"
        )
    if {
        k: v for k, v in objectives["control"].items() if k != "match_rollout_noise"
    } != {
        k: v
        for k, v in objectives["correlated_noise"].items()
        if k != "match_rollout_noise"
    }:
        raise ValueError("Training objectives differ beyond the loss noise")
    a, b = initial["control"], initial["correlated_noise"]
    if (
        a["epoch"] != 0
        or b["epoch"] != 0
        or a["model"].keys() != b["model"].keys()
        or any(not torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
    ):
        raise ValueError("Initial DiT weights differ")
    return selected


def check_batch_size_dits(ae_run, runs, expected_batches):
    """Match AE caches, initialization and training except for batch size."""
    if set(runs) != set(expected_batches):
        raise ValueError("Specify an expected training batch size for every run")
    selected = check_diffusion_runs(ae_run, runs)
    first = next(iter(runs))
    initial = load_checkpoint(runs[first] / "diffusion/initial_weights.pt")
    baseline_objective = json.loads(
        (runs[first] / "diffusion/objective.json").read_text()
    )
    for name, run in runs.items():
        saved = selected[name]
        if saved["parameters"] != selected[first]["parameters"]:
            raise ValueError(f"{name}: denoiser/sampler parameters differ")
        if saved["training_settings"]["batch_size"] != expected_batches[name]:
            raise ValueError(f"{name}: unexpected training batch size")
        ignored = {"batch_size", "objective_digest"}
        actual = {
            k: v for k, v in saved["training_settings"].items() if k not in ignored
        }
        expected = {
            k: v
            for k, v in selected[first]["training_settings"].items()
            if k not in ignored
        }
        if actual != expected:
            raise ValueError(f"{name}: training differs beyond batch size")
        objective_path = run / "diffusion/objective.json"
        if (
            file_digest(objective_path)
            != saved["training_settings"]["objective_digest"]
        ):
            raise ValueError(f"{name}: objective changed since training")
        objective = json.loads(objective_path.read_text())
        # The original control used its training batch for validation. The
        # larger-batch experiment explicitly keeps validation at that same size.
        validation_batch = objective.get(
            "validation_batch_size", expected_batches[name]
        )
        baseline_validation = baseline_objective.get(
            "validation_batch_size", expected_batches[first]
        )
        if validation_batch != baseline_validation:
            raise ValueError(f"{name}: validation batch differs")
        ignored = {"matched_control", "batch_size", "validation_batch_size"}
        if {k: v for k, v in objective.items() if k not in ignored} != {
            k: v for k, v in baseline_objective.items() if k not in ignored
        }:
            raise ValueError(f"{name}: objective differs beyond batch size")
        start = load_checkpoint(run / "diffusion/initial_weights.pt")
        if start["epoch"] != 0 or initial["epoch"] != 0:
            raise ValueError(f"{name}: expected epoch-zero initialization")
        if start["model"].keys() != initial["model"].keys() or any(
            not torch.equal(start["model"][k], initial["model"][k])
            for k in initial["model"]
        ):
            raise ValueError(f"{name}: initial transition weights differ")
    return selected


def check_matched_dits(ae_run, runs):
    """Require the same frozen AEs, initial weights and training settings."""
    selected = check_diffusion_runs(ae_run, runs)
    initial = {}
    for name, run in runs.items():
        start = load_checkpoint(run / "diffusion/initial_weights.pt")
        if start["epoch"] != 0:
            raise ValueError(f"{name}: expected epoch-zero initialization")
        initial[name] = start["model"]
    first = next(iter(selected))
    for name, saved in selected.items():
        for key, excluded in (
            ("parameters", {"residual_film_only"}),
            ("training_settings", {"objective_digest"}),
        ):
            left = {k: v for k, v in saved[key].items() if k not in excluded}
            right = {k: v for k, v in selected[first][key].items() if k not in excluded}
            if left != right:
                raise ValueError(f"{name}: unmatched {key}")
        if initial[name].keys() != initial[first].keys() or any(
            not torch.equal(initial[name][k], initial[first][k]) for k in initial[first]
        ):
            raise ValueError(f"{name}: initial weights differ")
    modes = [
        s["parameters"].get("residual_film_only", False) for s in selected.values()
    ]
    if sorted(modes) != [False, True]:
        raise ValueError("Choose one residual-only and one full-path DiT")
    return selected


def check_coordinate_dits(ae_run, runs):
    """Verify that only latent coordinates differ between the DiT experiments."""
    selected = check_diffusion_runs(ae_run, runs)
    first = next(iter(runs))
    initial = load_checkpoint(runs[first] / "diffusion/initial_weights.pt")
    for name, run in runs.items():
        if selected[name]["parameters"] != selected[first]["parameters"]:
            raise ValueError(
                f"{name}: coordinate comparison has different architectures"
            )
        # The objective digest includes the new coordinate transform identity.
        actual = {
            k: v
            for k, v in selected[name]["training_settings"].items()
            if k != "objective_digest"
        }
        expected = {
            k: v
            for k, v in selected[first]["training_settings"].items()
            if k != "objective_digest"
        }
        if actual != expected:
            raise ValueError(
                f"{name}: coordinate comparison has different training settings"
            )
        start = load_checkpoint(run / "diffusion/initial_weights.pt")
        if start["epoch"] != 0 or initial["epoch"] != 0:
            raise ValueError(f"{name}: expected epoch-zero initialization")
        if start["model"].keys() != initial["model"].keys() or any(
            not torch.equal(start["model"][k], initial["model"][k])
            for k in initial["model"]
        ):
            raise ValueError(f"{name}: initial weights differ")
    return selected


def check_paired_forecasts(
    runs, archives, *, compare_raw_latents=False, same_autoencoders=True
):
    """Check equal forcing/noise and initial states, never decoded restarts.

    Coordinate experiments must compare histories AFTER undoing each run's saved
    normalization. Terminal noise remains paired in diffusion coordinates.
    For comparisons across AEs, callers verify the same observed input source
    separately; latent values and AE parameters are then expected to differ.
    """
    if compare_raw_latents and not same_autoencoders:
        raise ValueError("Raw latent equality requires the same autoencoders")
    first = next(iter(runs))
    baseline = archives[first].record
    histories = load_checkpoint(runs[first] / "ar_rollout/initial_state.pt")
    components = ("atmosphere", "ocean")
    baseline_normalizers = (
        [load_latents(runs[first], c)["normalizer"] for c in components]
        if compare_raw_latents
        else None
    )
    for name, run in runs.items():
        record = archives[name].record
        if record["run_identity"] != model_identity(run, diffusion=True):
            raise ValueError(f"{name}: rollout checkpoint changed")
        for key in (
            "seed",
            "members",
            "valid_times",
            "co2_ppm",
            "sampler",
            "runtime_device",
            "guidance_scale",
            "component_parameters",
            "initialization_time",
            "inference_batch_size",
        ):
            if key == "component_parameters" and not same_autoencoders:
                continue
            # Unconditioned forecasts omit guidance_scale. Both omission and
            # 1 mean ordinary sampling, allowing the no-CO2 versus CO2 comparison.
            default = 1.0 if key == "guidance_scale" else None
            if record.get(key, default) != baseline.get(key, default):
                raise ValueError(f"{name}: paired rollout setting differs: {key}")
        initial = load_checkpoint(run / "ar_rollout/initial_state.pt")
        np.testing.assert_array_equal(initial["times"], histories["times"])
        pairs = (
            zip(initial["history"], histories["history"]) if same_autoencoders else ()
        )
        for i, (actual, expected) in enumerate(pairs):
            actual, expected = actual.cpu(), expected.cpu()
            if compare_raw_latents:
                normalizer = load_latents(run, components[i])["normalizer"]
                months = xr.DataArray(initial["times"], dims="time").dt.month.values
                actual = normalizer.denormalize(actual, months=months)
                expected = baseline_normalizers[i].denormalize(expected, months=months)
            # Independently encoded MPS batches can differ at float32 roundoff.
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        # A few saved noise states confirm pairing independently of the forecast
        # seed record. Atmospheric/ocean AR(1) timescales are checked above in
        # the constructor parameters; evolved latents are expected to differ.
        for step in sorted({1, min(120, record["months"]), record["months"]}):
            path = f"ar_rollout/month-{step:06d}.zarr/forecast_state.pt"
            actual, expected = load_checkpoint(run / path), load_checkpoint(
                runs[first] / path
            )
            for a, b in zip(actual["noise"], expected["noise"]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
