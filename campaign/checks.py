"""Checks that must pass before a campaign stage is marked complete."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from monthly_diffusion.calibration import calibrate_noise, load_noise_calibration
from monthly_diffusion.checkpoints import (
    file_digest,
    load_checkpoint,
    load_latents,
    model_identity,
    read_run,
)
from monthly_diffusion.loading import decode_chunk, load_normalizer
from monthly_diffusion.rollout import co2_values
from monthly_diffusion.sampler import refined_timesteps


def verify_selection(directory, expected_settings=None, expected_parameters=None):
    """A selected EMA is final only after early stopping or the epoch budget."""
    directory = Path(directory)
    selected = load_checkpoint(directory / "model.pt")
    latest = load_checkpoint(directory / "latest.pt")
    settings = latest["settings"]
    if not (
        latest["epoch"] >= settings["epochs"] or latest["stale"] >= settings["patience"]
    ):
        raise ValueError(
            f"Premature selected checkpoint (possibly walltime): {directory}"
        )
    for key in ("optimizer", "ema", "rng", "step", "history"):
        if key not in latest:
            raise ValueError(f"Missing training restart field: {key}")
    best = latest["best_snapshot"]
    if (
        best is None
        or selected["epoch"] != best["epoch"]
        or selected["score"] != best["score"]
    ):
        raise ValueError("Selected model is not the committed best validation EMA")
    if not np.isfinite(selected["score"]):
        raise ValueError("Nonfinite selected validation score")
    if selected["model"].keys() != best["model"].keys() or any(
        not torch.equal(v, best["model"][k]) or not torch.isfinite(v).all()
        for k, v in selected["model"].items()
    ):
        raise ValueError("Selected weights differ from the committed best EMA")
    if (
        selected["setup_digest"] != file_digest(directory / "setup.pt")
        or latest["setup_digest"] != selected["setup_digest"]
    ):
        raise ValueError("Checkpoint preprocessing/setup identity mismatch")
    for saved, expected in (
        (settings, expected_settings),
        (selected["parameters"], expected_parameters),
    ):
        for key, value in (expected or {}).items():
            if json.dumps(saved[key]) != json.dumps(value):
                raise ValueError(f"Release setting differs: {directory}/{key}")
    return dict(
        selected_epoch=selected["epoch"],
        last_epoch=latest["epoch"],
        score=selected["score"],
        stopped_by=(
            "epoch budget"
            if latest["epoch"] >= settings["epochs"]
            else "early stopping"
        ),
    )


def verify_training(run, case, baseline, *, diffusion=False):
    run = Path(run)
    details, files = {}, []
    components = ("diffusion",) if diffusion else ("atmosphere", "ocean")
    for component in components:
        key = "transition_factorized_2blocks/diffusion" if diffusion else component
        reference = baseline["selected"][key]
        settings = dict(reference["training_settings"], seed=case["seed"])
        settings.pop(
            "objective_digest"
        )  # Contains this case's dates/source identities.
        parameters = dict(reference["parameters"])
        if diffusion:
            for key in ("atmosphere_tau", "ocean_tau", "co2_mean", "co2_std"):
                parameters.pop(key)
        details[component] = verify_selection(run / component, settings, parameters)
        filenames = [
            "model.pt",
            "latest.pt",
            "best.pt",
            "setup.pt",
            "training_options.pt",
            "initial_weights.pt",
            "objective.json",
        ]
        if not diffusion:
            filenames += ["latents.pt", "normalizer.pt"]
            cache = load_latents(run, component)
            load_normalizer(run, component)
            for split, start, end in (
                ("training", "train_start", "train_end"),
                ("validation", "validation_start", "validation_end"),
            ):
                dates = pd.date_range(
                    f"{case[start]}-01-01", f"{case[end]}-12-01", freq="MS"
                )
                actual = cache[f"{split}_time"].dt.strftime("%Y-%m").values
                np.testing.assert_array_equal(actual, dates.strftime("%Y-%m"))
                nodes = 10 * 4 ** parameters["mesh_levels"][-1] + 2
                if (
                    cache[split].shape
                    != (len(dates), nodes, parameters["latent_channels"])
                    or not torch.isfinite(cache[split]).all()
                ):
                    raise ValueError("Unexpected posterior-mean cache shape/values")
            pp = load_checkpoint(run / component / "setup.pt")["preprocessor"]
            for attr in (
                "centering",
                "gridpoint_scaling",
                "mask_constant_cells",
                "ocean_support",
                "co2_transform",
                "co2_reference_ppm",
            ):
                if getattr(pp, attr) != reference["preprocessing"][attr]:
                    raise ValueError(f"Release preprocessing differs: {attr}")
            if [vars(v) for v in pp.variables] != reference["variables"]:
                raise ValueError("Variable order, units, transforms or weights changed")
        files += [run / component / name for name in filenames]
    source = read_run(run)
    for name, first, last in (
        ("training_period", "train_start", "train_end"),
        ("validation_period", "validation_start", "validation_end"),
    ):
        if source[name] != [f"{case[first]}-01", f"{case[last]}-12"]:
            raise ValueError("Run dates differ from the manifest")
    files += [run / "run.json"]
    if diffusion:
        files += [run / "ae_source.json"]
        taus = load_noise_calibration(run.parent)
        p = load_checkpoint(run / "diffusion/model.pt")["parameters"]
        np.testing.assert_allclose(
            [p["atmosphere_tau"], p["ocean_tau"]], taus, rtol=0, atol=0
        )
    return files, details


def verify_calibration(run):
    taus = load_noise_calibration(run)
    details, files = {}, [Path(run) / "calibration.json"]
    for component, expected in zip(("atmosphere", "ocean"), taus):
        cache = load_latents(run, component)
        rho, tau = calibrate_noise(
            cache["training"].double().numpy(), cache["training_time"].dt.month.values
        )
        np.testing.assert_allclose(tau, expected, rtol=1e-12, atol=0)
        load_normalizer(run, component)
        files += [
            Path(run) / component / name
            for name in ("model.pt", "setup.pt", "latents.pt", "normalizer.pt")
        ]
        details[component] = dict(rho1=rho, tau_months=tau)
    return files, details


def verify_decoded_chunk(run, saved, *, device="cuda"):
    """Decode one committed chunk, checking the train-fitted physical masks."""
    decoded = decode_chunk(run, saved, device=device, batch_size=4)
    expected_names = []
    for component in ("atmosphere", "ocean"):
        setup = load_checkpoint(Path(run) / component / "setup.pt")
        pp, statics = setup["preprocessor"], setup["statics"]
        np.testing.assert_array_equal(decoded.lat, statics.lat)
        np.testing.assert_array_equal(decoded.lon, statics.lon)
        for spec in pp.variables:
            expected_names.append(spec.name)
            field = decoded[spec.name]
            if (
                field.dims != ("time", "member", "lat", "lon")
                or field.attrs.get("units") != spec.units
            ):
                raise ValueError(f"Unexpected decoded dimensions/units: {spec.name}")
            stats = pp.stats[spec.name]
            support = stats.get("data_mask", stats["mask"])
            if component == "ocean" and pp.ocean_support == "sst":
                support = support & pp.ocean_support_mask
            support = np.broadcast_to(np.asarray(support), field.shape)
            if (
                not np.isfinite(field.values[support]).all()
                or not np.isnan(field.values[~support]).all()
            ):
                raise ValueError(f"Invalid physical values or mask: {spec.name}")
    if list(decoded.data_vars) != expected_names:
        raise ValueError("Decoded variable order changed")
    np.testing.assert_array_equal(decoded.time, saved["atmosphere"].time)
    np.testing.assert_array_equal(decoded.member, saved["atmosphere"].member)
    return dict(
        variables=expected_names,
        dimensions=dict(decoded.sizes),
        dates=decoded.time.dt.strftime("%Y-%m").values.tolist(),
    )


def verify_archive(
    run, archive, spec, source, forcing, *, device="cuda", timesteps=None
):
    archive, run = Path(archive), Path(run)
    identity_path = archive / "identity.json"
    identity = json.loads(identity_path.read_text())
    identity_hash = file_digest(identity_path)
    expected = dict(
        first_month=spec["first_month"],
        months=spec["months"],
        members=1,
        seed=spec["seed"],
        constant_co2_ppm=None,
        initial_months=[f"{spec['start_year']}-01", f"{spec['start_year']}-02"],
    )
    if any(identity[key] != value for key, value in expected.items()):
        raise ValueError("Archive initialization, seed, length or forcing mode differs")
    if identity["models"] != model_identity(run, diffusion=True) or identity[
        "initial_source"
    ]["path"] != str(Path(source).resolve()):
        raise ValueError("Archive uses different models or held-out initial member")
    if identity["sampler_timesteps"] != list(
        refined_timesteps(5) if timesteps is None else timesteps
    ):
        raise ValueError("Archive sampler differs")
    paths = sorted(archive.glob("chunk-*.pt"))
    if [p.name for p in paths] != [
        f"chunk-{i:05d}.pt" for i in range((spec["months"] + 11) // 12)
    ]:
        raise ValueError("Archive is incomplete or has unexpected chunks")
    initial = load_checkpoint(archive / "initial_state.pt")
    if initial["step"] != 0 or [str(t)[:7] for t in initial["times"]] != list(
        reversed(expected["initial_months"])
    ):
        raise ValueError("Wrong initialization dates or step")
    dates = pd.date_range(spec["first_month"], periods=spec["months"], freq="MS")
    parameters = load_checkpoint(run / "diffusion/model.pt")["parameters"]
    for i, path in enumerate(paths):
        saved = load_checkpoint(path)
        if saved["identity_sha256"] != identity_hash or saved["identity"] != identity:
            raise ValueError("Chunk model/forcing identity differs")
        if "noise" in saved:
            raise ValueError("Monthly noise archives are not part of this campaign")
        first, stop = i * 12, min((i + 1) * 12, len(dates))
        restart = saved["restart"]
        if (
            restart["step"] != stop
            or [str(t)[:7] for t in restart["times"]]
            != dates[stop - 2 : stop][::-1].strftime("%Y-%m").tolist()
        ):
            raise ValueError("Restart chronology differs from chunk")
        if not {"torch", "numpy", "python"} <= restart["rng"].keys():
            raise ValueError("Incomplete restart RNG state")
        if identity["device"].startswith("cuda") and "cuda" not in restart["rng"]:
            raise ValueError("Missing CUDA restart RNG")
        for c, component in enumerate(("atmosphere", "ocean")):
            values = saved[component]
            shape = (
                stop - first,
                1,
                parameters["n_latent_tokens"],
                parameters[f"{component}_latent_channels"],
            )
            if (
                values.dims != ("time", "member", "node", "channel")
                or values.shape != shape
                or not np.isfinite(values.values).all()
            ):
                raise ValueError("Wrong latent dimensions or nonfinite values")
            np.testing.assert_array_equal(
                values.time.dt.strftime("%Y-%m"), dates[first:stop].strftime("%Y-%m")
            )
            np.testing.assert_array_equal(values.member, [0])
            np.testing.assert_array_equal(
                restart["history"][c], values.values[-2:][::-1].transpose(1, 0, 2, 3)
            )
            noise = restart["noise"][c]
            if noise.shape != shape[1:] or not torch.isfinite(noise).all():
                raise ValueError("Missing/nonfinite last terminal noise")
        np.testing.assert_array_equal(
            saved["co2"], co2_values(forcing, saved["atmosphere"].time)
        )
    # One full final chunk per trajectory: no physical-field archive is written.
    decoded = verify_decoded_chunk(run, saved, device=device)
    files = [identity_path, archive / "initial_state.pt", *paths]
    return files, dict(
        trajectory=spec, months=len(dates), chunks=len(paths), sample_decode=decoded
    )
