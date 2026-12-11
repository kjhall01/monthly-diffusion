"""Write a complete checkpoint before replacing its previous version."""

from pathlib import Path
import pickle
import hashlib
import json
import re
from copy import deepcopy
from types import SimpleNamespace
import torch


class _LegacyUnpickler(pickle.Unpickler):
    """Read saved preprocessing objects from before the package was simplified."""

    def find_class(self, module, name):
        module = {
            "monthly_diffusion.data.configs": "monthly_diffusion.preprocessing",
            "workflows.settings": "monthly_diffusion.preprocessing",
            "workflows.variables": "monthly_diffusion.preprocessing",
            "workflows.data.preprocessing": "monthly_diffusion.preprocessing",
            "monthly_diffusion.data.preprocessing": "monthly_diffusion.preprocessing",
        }.get(module, module)
        return super().find_class(module, name)


def load_checkpoint(path, *, map_location="cpu", weights_only=False):
    """Load a trusted run file, including the old preprocessing module paths."""
    if weights_only:
        return torch.load(path, map_location=map_location, weights_only=True)
    reader = SimpleNamespace(
        __name__="checkpoint_pickle", Unpickler=_LegacyUnpickler, load=pickle.load
    )
    return torch.load(
        path, map_location=map_location, weights_only=False, pickle_module=reader
    )


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def current_name(old_name):
    name = old_name
    if ".context.positions." in name:
        if "encoder.context.positions.0.net." in name:
            return name.replace("encoder.context.positions.0.net.", "encoder.position.")
        return None
    if "decoder.context.grid_xyz" in name:
        return None
    name = name.replace(".context.conditions.", ".film.")
    name = name.replace(".context.pools.", ".static_pools.")
    name = name.replace(".context.grid_xyz", ".grid_xyz")
    if ".film." in name:
        name = name.replace(".static.net.", ".static.")
        name = name.replace(".time.month.", ".month.")
        name = name.replace(".time.net.", ".month_affine.")
        name = name.replace(".time.co2_shift.", ".co2_shift.")
    return re.sub(
        r"\.refiners\.(\d+)\.layers\.(\d+)\.", r".refiners.\1.\2.spatial.", name
    )


def translate_weights(weights):
    translated = {}
    for name, value in weights.items():
        new_name = current_name(name)
        if new_name is not None:
            translated[new_name] = value
    return translated


def load_autoencoder_weights(model, weights):
    model.load_state_dict(translate_weights(weights))
    if any(".context." in name for name in weights):
        model._legacy_weights = weights


def restore_autoencoder_training(model, optimizer, ema, saved):
    """Translate old parameter names/order, including an interrupted AdamW/EMA."""
    load_autoencoder_weights(model, saved["model"])
    ema.state = translate_weights(saved["ema"])
    optimizer_state = saved["optimizer"]
    if any(".context." in name for name in saved["model"]):
        optimizer_state = deepcopy(optimizer_state)
        parameters = dict(model.named_parameters(remove_duplicate=False))
        old_parameters, seen = [], set()
        # state_dict follows module registration order, just as parameters() did.
        # Keep slots for the old unused position heads, but skip shared FiLM aliases.
        for old_name in saved["model"]:
            name = current_name(old_name)
            if name in parameters and id(parameters[name]) not in seen:
                old_parameters.append(name)
                seen.add(id(parameters[name]))
            elif old_name.startswith("encoder.context.positions.") and name is None:
                old_parameters.append(None)
        groups = optimizer_state["param_groups"]
        if len(groups) != 1 or len(groups[0]["params"]) != len(old_parameters):
            raise ValueError("Unrecognized historical autoencoder optimizer layout")
        old_ids = dict(zip(old_parameters, groups[0]["params"]))
        current_ids = optimizer.state_dict()["param_groups"][0]["params"]
        state = {}
        for (name, _), current_id in zip(model.named_parameters(), current_ids):
            old_id = old_ids[name]
            if old_id in optimizer_state["state"]:
                state[current_id] = optimizer_state["state"][old_id]
        groups[0]["params"] = current_ids
        optimizer_state["state"] = state
    optimizer.load_state_dict(optimizer_state)


def checkpoint_weights(model):
    """Return live weights in the format in which this particular model was loaded."""
    current = model.state_dict()
    if hasattr(model, "_legacy_weights"):
        result = {}
        for name, old_value in model._legacy_weights.items():
            mapped = current_name(name)
            result[name] = old_value if mapped is None else current[mapped]
        return result
    if hasattr(model, "atmosphere") and hasattr(model, "ocean"):
        if hasattr(model.atmosphere, "_legacy_weights") or hasattr(
            model.ocean, "_legacy_weights"
        ):
            result = {}
            for component in ("atmosphere", "ocean"):
                for name, value in checkpoint_weights(
                    getattr(model, component)
                ).items():
                    result[f"{component}.{name}"] = value
            return result
    return current


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_run(directory):
    path = Path(directory) / "run.json"
    record = json.loads(path.read_text())
    if record.get("format_version") != 2:
        raise ValueError("Unrecognized run directory format")
    return record


def load_latents(directory, component):
    """Read a fixed training/validation cache and verify the selected AE identity."""
    directory = Path(directory) / component
    cache = load_checkpoint(
        directory / "latents.pt", map_location="cpu", weights_only=False
    )
    if cache["model_digest"] != file_digest(directory / "model.pt") or cache[
        "setup_digest"
    ] != file_digest(directory / "setup.pt"):
        raise ValueError(
            f"{component} latent cache belongs to a different AE or preprocessing"
        )
    return cache


def model_identity(directory, *, diffusion=False):
    """Identify only the models needed by this product, including preprocessing."""
    directory = Path(directory)
    if not (directory / "run.json").exists():
        return {"legacy_model": file_digest(directory / "model.pt")}
    components = ["atmosphere", "ocean"] + (["diffusion"] if diffusion else [])
    return {
        component: {
            filename: file_digest(directory / component / filename)
            for filename in (
                ("model.pt", "setup.pt", "normalizer.pt")
                if component != "diffusion"
                and (directory / component / "normalizer.pt").exists()
                else ("model.pt", "setup.pt")
            )
        }
        for component in components
    }


def autoencoder_parameters(model):
    encoder = model.encoder
    decoder = model.decoder
    parameters = dict(
        width=encoder.width,
        latent_channels=encoder.latent_channels,
        mesh_levels=encoder.geometry.mesh_levels,
        rotation=encoder.geometry.rotation,
        refiners=encoder.refiner_counts,
        co2_film_levels=encoder.co2_film_levels,
        condition_on_co2=encoder.condition_on_co2,
        mask_aware=model.mask_aware,
        refiner_mlp_ratio=encoder.refiner_mlp_ratio,
        residual_film_only=decoder.residual_film_only,
        mask_policy=encoder.mask_policy,
    )
    if getattr(encoder, "calendar", "monthly") != "monthly":
        parameters["calendar"] = encoder.calendar
    # Omit new defaults so existing setup identities and archive resumes match.
    if encoder.film_hidden_width != encoder.width:
        parameters["film_hidden_width"] = encoder.film_hidden_width
    if encoder.film_month_width != encoder.film_hidden_width:
        parameters["film_month_width"] = encoder.film_month_width
    if encoder.film_month_depth != 2:
        parameters["film_month_depth"] = encoder.film_month_depth
    if encoder.film_co2_width is not None:
        parameters["film_co2_width"] = encoder.film_co2_width
        parameters["film_co2_depth"] = encoder.film_co2_depth
    if encoder.legacy_boolean_masks:
        parameters["legacy_boolean_masks"] = True
    if encoder.full_path_film:
        parameters["encoder_full_path_film"] = True
    if encoder.conditioned_pooling:
        parameters["encoder_conditioned_pooling"] = True
    if encoder.variational:
        parameters["variational"] = True
    if decoder.transfer_bypass:
        parameters["transfer_bypass"] = True
    if encoder.spatial_latent_normalization:
        parameters["spatial_latent_normalization"] = True
    if decoder.condition_transfers != decoder.transfer_bypass:
        parameters["condition_transfers"] = decoder.condition_transfers
    if model.climate_latent is not None:
        parameters["latent_climate"] = True
    return parameters


def diffusion_parameters(model):
    """Checkpoint constructor record, retaining the release's parameter names."""
    from .sampler import TIMESTEPS

    head = model.atmosphere
    result = dict(
        atmosphere_latent_channels=model.atmosphere_latent_channels,
        ocean_latent_channels=model.ocean_latent_channels,
        n_latent_tokens=model.n_latent_tokens,
        width=head.hidden_channels,
        depth=head.n_layers,
        n_heads=head.n_heads,
        ffn_ratio=model.ffn_ratio,
        time_embedding_channels=head.time_embedding_channels,
        atmosphere_tau=model.atmosphere_tau,
        ocean_tau=model.ocean_tau,
        coupling=model.coupling.value,
        cross_gradients=False,
        denoiser="factorized_frozen_dit",
        calendar_width=head.network.calendar_width,
        condition_on_co2=True,
        co2_dropout=0.0,
        co2_mean=head.co2_mean,
        co2_std=head.co2_std,
        co2_transform="log_ratio",
        co2_reference_ppm=head.co2_reference_ppm,
    )
    if tuple(model.sampler_timesteps) != tuple(TIMESTEPS):
        result["sampler_timesteps"] = model.sampler_timesteps
    return result


def check_diffusion_mesh(parameters, autoencoder_parameters):
    level = autoencoder_parameters["mesh_levels"][-1]
    if parameters["n_latent_tokens"] != 10 * 4**level + 2:
        raise ValueError("Diffusion tokens differ from the AE latent mesh")
