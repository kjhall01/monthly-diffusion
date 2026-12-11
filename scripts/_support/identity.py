"""Small immutable experiment records; model math does not depend on these."""

import hashlib
import json
from pathlib import Path
import torch
from monthly_diffusion.checkpoints import load_checkpoint, atomic_save


def guard_cache(path, record):
    """Do not silently reuse results if the model or source products changed."""
    text = json.dumps(record, sort_keys=True, indent=2)
    if path.exists():
        if json.loads(path.read_text()) != json.loads(text):
            raise ValueError(
                f"Source identity changed; choose a new output directory: {path}"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(text + "\n")
    pending.replace(path)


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
