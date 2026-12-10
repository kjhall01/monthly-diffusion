"""A reversible, linear CO2 background in the existing AE latent coordinates."""

import torch
from torch import nn


class CO2Background(nn.Module):
    """r = (z - B * centered_ppm / 100) / scale; B alone may be learned.

    The reference concentration and per-channel scales are fitted once on
    training data. They are buffers, so optimization cannot change the units.
    No monthly climatology or additional spatial mean is removed here.
    """

    def __init__(self, nodes, channels, *, learn=True):
        super().__init__()
        slope = torch.zeros(nodes, channels)
        if learn:
            self.slope = nn.Parameter(slope)
        else:
            self.register_buffer("slope", slope)
        self.register_buffer("reference_ppm", torch.tensor(280.0))
        self.register_buffer("scale", torch.ones(channels))

    def background(self, co2, like):
        if co2 is None:
            raise ValueError("CO2 background requires forcing for every state")
        ppm = torch.as_tensor(co2, dtype=like.dtype, device=like.device)
        if ppm.ndim and ppm.shape != like.shape[:-2]:
            raise ValueError("CO2 must match latent batch/time dimensions")
        if not torch.isfinite(ppm).all() or (ppm <= 0).any():
            raise ValueError("CO2 must be finite and positive")
        return ((ppm - self.reference_ppm) / 100)[..., None, None] * self.slope

    def residual(self, latent, co2):
        return (latent - self.background(co2, latent)) / self.scale

    def restore(self, residual, co2):
        return residual * self.scale + self.background(co2, residual)

    def history_residual(self, history, co2_history):
        """Histories concatenate current/previous; forcing is previous/current."""
        if co2_history is None:
            raise ValueError("Supply previous/current CO2 for the latent histories")
        ppm = torch.as_tensor(co2_history, device=history.device, dtype=history.dtype)
        if ppm.shape != (history.shape[0], 2):
            raise ValueError("History CO2 must have shape (batch, 2), previous/current")
        current, previous = history.chunk(2, dim=-1)
        return torch.cat(
            (self.residual(current, ppm[:, 1]), self.residual(previous, ppm[:, 0])),
            dim=-1,
        )
