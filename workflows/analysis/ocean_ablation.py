"""Identity checks and small helpers for the ocean mask/sea-ice-weight study."""

import hashlib
import json
import os
import shutil
from pathlib import Path
import numpy as np
import torch
import xarray as xr
from monthly_diffusion.checkpoints import file_digest, load_checkpoint, atomic_save
from workflows.analysis.model_comparison import guard_cache

# Name, ocean ECC mask policy, relative weight of EACH sea-ice variable.
CASES = (
    ("attenuation_equal", "legacy", 1.0),
    ("attenuation_half_ice", "legacy", 0.5),
    ("support_equal", "support", 1.0),
    ("support_half_ice", "support", 0.5),
)


def variable_weights(variables, ice_weight):
    """Keep total weight one; only SIC/SIVOL's relative contribution changes."""
    if not 0 < ice_weight <= 1:
        raise ValueError("Sea-ice relative weight must be in (0, 1]")
    names = [v.name for v in variables]
    if not {"sic", "sivol"}.issubset(names):
        raise ValueError("This experiment requires SIC and sea-ice volume")
    weights = torch.tensor(
        [ice_weight if n in ("sic", "sivol") else 1.0 for n in names]
    )
    return weights / weights.sum()


def prepare_ocean_case(source, run, mask_policy, ice_weight):
    """Reuse only the original atmosphere; the ocean gets fresh model files."""
    source, run = Path(source).resolve(), Path(run).resolve()
    if source == run:
        raise ValueError("Use a new run directory")
    files = ["run.json", "ocean/setup.pt"] + [
        f"atmosphere/{f}" for f in ("model.pt", "setup.pt", "latents.pt")
    ]
    identity = dict(
        source=str(source),
        files={f: file_digest(source / f) for f in files},
        mask_policy=mask_policy,
        ice_weight=ice_weight,
    )
    if run.exists() and any(run.iterdir()) and not (run / "experiment.json").exists():
        raise FileExistsError(f"Not an experiment run: {run}")
    guard_cache(run / "experiment.json", identity)
    target = run / "run.json"
    if target.exists():
        if file_digest(target) != identity["files"]["run.json"]:
            raise ValueError("Source data/splits changed")
    else:
        shutil.copyfile(source / "run.json", target)
    for filename in files:
        if not filename.startswith("atmosphere/"):
            continue
        target = run / filename
        target.parent.mkdir(exist_ok=True)
        if target.exists() or target.is_symlink():
            if file_digest(target) != identity["files"][filename]:
                raise ValueError(f"Fixed atmosphere changed: {target}")
        else:
            target.symlink_to(os.path.relpath(source / filename, target.parent))
    return identity


def record_initial_weights(model, path, shared_path):
    """Persist epoch-zero weights and require identical tensors across cases."""
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.numpy().tobytes())
    record = dict(model=state, epoch=0, initial_state_sha256=digest.hexdigest())
    for filename in (Path(shared_path), Path(path)):
        if filename.exists():
            old = load_checkpoint(filename)
            if (
                old["epoch"] != 0
                or old["model"].keys() != state.keys()
                or any(not torch.equal(old["model"][k], v) for k, v in state.items())
            ):
                raise ValueError(f"Initial weights differ: {filename}")
        else:
            atomic_save(record, filename)
    return record["initial_state_sha256"]


def check_cases(study, *, transitions=False):
    """Reject changed atmosphere, loss factors, architecture or cached inputs."""
    from workflows.analysis.diffusion_comparison import check_diffusion_runs

    study = Path(study)
    atmosphere = None
    selected = {}
    for name, policy, ice_weight in CASES:
        ae = study / name / "ae"
        identity = json.loads((ae / "experiment.json").read_text())
        prepare_ocean_case(identity["source"], ae, policy, ice_weight)
        saved = load_checkpoint(ae / "ocean/model.pt")
        p = saved["parameters"]
        if p["mask_policy"] != policy or bool(p.get("legacy_boolean_masks")) != (
            policy == "legacy"
        ):
            raise ValueError(f"Wrong mask policy: {name}")
        if (
            p.get("transfer_bypass")
            or p.get("residual_film_only")
            or p.get("refiner_mlp_ratio")
        ):
            raise ValueError(f"Architecture changed beyond masks: {name}")
        actual = [
            file_digest(ae / "atmosphere" / f)
            for f in ("model.pt", "setup.pt", "latents.pt")
        ]
        if atmosphere is not None and atmosphere != actual:
            raise ValueError("Atmosphere differs between cases")
        atmosphere = actual
        pp = load_checkpoint(ae / "ocean/setup.pt")["preprocessor"]
        expected = variable_weights(pp.variables, ice_weight)
        weights = torch.tensor([v.weight for v in pp.variables])
        torch.testing.assert_close(weights / weights.sum(), expected, rtol=0, atol=0)
        if transitions:
            run = study / name / "transition"
            selected.update(check_diffusion_runs(ae, {name: run}))
    return selected


def historical_maps(reference, fields, support, years, *, reconstructions=()):
    """Stream climatologies and paired AE errors over identical valid cells.

    Each month uses reference-finite cells intersected with the fixed training
    data mask. Keep member climatologies until the final average. Autonomous
    rollouts get climatology biases, never paired trajectory-error scores.
    """
    from workflows.analysis.trajectory import complete_period

    reference = complete_period(reference, years).reset_coords(drop=True)
    fields = {
        name: complete_period(f, years).reset_coords(drop=True)
        for name, f in fields.items()
    }
    template = reference.isel(time=0, drop=True).compute()
    count = xr.zeros_like(template, dtype=np.int64)
    totals, squared = {}, {}
    for year in range(years[0], years[1] + 1):
        truth = reference.sel(time=str(year)).compute().astype("float64")
        valid = np.isfinite(truth) & support
        count += valid.sum("time")
        for name, field in {"reference": reference, **fields}.items():
            block = (
                truth
                if name == "reference"
                else field.sel(time=str(year)).compute().astype("float64")
            )
            xr.align(block, truth, support, join="exact", exclude={"member"})
            if bool((valid & ~np.isfinite(block)).any()):
                raise ValueError(
                    f"Nonfinite {name}/{reference.name} on reference support"
                )
            total = block.where(valid, 0).sum("time")
            totals[name] = totals.get(name, 0) + total
            if name in reconstructions:
                error = (block - truth).where(valid, 0) ** 2
                squared[name] = squared.get(name, 0) + error.sum("time")
    products = []
    denominator = count.where(count > 0)
    reference_mean = totals["reference"] / denominator
    for name, total in totals.items():
        mean = total / denominator
        if "member" in mean.dims:
            mean = mean.mean("member")
        product = xr.Dataset({"climatology": mean, "bias": mean - reference_mean})
        if name in squared:
            product["reconstruction_rmse"] = np.sqrt(squared[name] / denominator)
        products.append(product.expand_dims(source=[name]))
    result = xr.concat(products, "source")
    result["valid_months"] = count
    result.attrs.update(
        period=str(years),
        units=reference.attrs.get("units", ""),
        support="Monthly reference-finite cells intersected with fixed training data mask",
    )
    return result
