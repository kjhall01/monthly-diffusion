"""Match the common random weights when changing the DiT conditioner."""

import torch
from monthly_diffusion.checkpoints import load_checkpoint


@torch.no_grad()
def match_dit_initialization(model, baseline_initial_weights, *, seed):
    """Copy only shared epoch-zero weights, never a trained transition.

    CO2 is removed from the context projection by retaining its history columns.
    New factorized FiLM heads keep their own zero-output initialization.
    """
    initial = load_checkpoint(baseline_initial_weights)
    if initial["epoch"] != 0 or initial["initialization"]["seed"] != seed:
        raise ValueError("Expected the matching seed's epoch-zero initial weights")
    baseline = initial["model"]
    copied = []
    for name, target in model.state_dict().items():
        if ".film." in name:
            continue
        if name not in baseline:
            raise ValueError(f"Baseline is missing shared parameter {name}")
        source = baseline[name]
        if name.endswith("context_proj.weight"):
            if source.shape != (target.shape[0], target.shape[1] + 2):
                raise ValueError(
                    "Expected to remove exactly the two CO2 context features"
                )
            source = source[:, : target.shape[1]]
        if source.shape != target.shape:
            raise ValueError(f"Shared parameter shape changed: {name}")
        target.copy_(source)
        copied.append(name)
    return copied
