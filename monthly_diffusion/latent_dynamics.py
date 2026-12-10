"""A small auxiliary predictor for learning easier-to-evolve AE coordinates."""

import torch
from torch import nn


class LowRankLatentPredictor(nn.Module):
    """Joint atmosphere/ocean one-month prediction: U(V history) + C forcing + b.

    The state operator has rank at most ``rank``. It mixes all mesh nodes and
    both components, with no activation, identity bypass or dense state matrix.
    Forcing is target-month sin/cos and log(CO2/280), already transformed by the
    caller. The calendar term is additive; A = U V does not vary with month.

    With history=2, inputs contain two chronological months [older, current].
    The linear map sees [current joint state, older joint state]. Its total
    rank is at most ``rank``; both lag blocks share the output subspace U.
    There is no nonlinear activation or identity/persistence bypass.

    This model is an auxiliary AE training objective. It is never attached to
    either exported AE, and is not needed by subsequent diffusion or rollout.
    """

    def __init__(
        self, nodes, atmosphere_channels=4, ocean_channels=4, rank=32, history=1
    ):
        super().__init__()
        if min(nodes, atmosphere_channels, ocean_channels, rank) < 1:
            raise ValueError("Node/channel counts and rank must be positive")
        self.nodes = nodes
        self.atmosphere_channels = atmosphere_channels
        self.ocean_channels = ocean_channels
        self.rank = rank
        if history not in (1, 2):
            raise ValueError("Use one or two observed history months")
        self.history = history
        self.atmosphere_size = nodes * atmosphere_channels
        size = self.atmosphere_size + nodes * ocean_channels
        if rank > size:
            raise ValueError("Rank cannot exceed the joint latent dimension")
        self.reduce = nn.Linear(history * size, rank, bias=False)
        self.expand = nn.Linear(rank, size, bias=False)
        self.forcing = nn.Linear(3, size)
        nn.init.zeros_(self.forcing.weight)
        nn.init.zeros_(self.forcing.bias)

    def forward(self, atmosphere, ocean, next_month, next_log_co2):
        batch = len(atmosphere)
        leading = (batch,) if self.history == 1 else (batch, self.history)
        if atmosphere.shape != (*leading, self.nodes, self.atmosphere_channels):
            raise ValueError("Unexpected atmosphere latent shape")
        if ocean.shape != (*leading, self.nodes, self.ocean_channels):
            raise ValueError("Unexpected ocean latent shape")
        if next_month.shape != (batch, 2) or next_log_co2.shape != (batch, 1):
            raise ValueError("Supply target-month sin/cos and transformed CO2")
        if self.history == 1:
            state = torch.cat((atmosphere.flatten(1), ocean.flatten(1)), dim=-1)
        else:
            # The target latent is never an input. Keep the latest month first,
            # consistent with the transition model's usual history convention.
            state = torch.cat(
                [
                    torch.cat(
                        (atmosphere[:, i].flatten(1), ocean[:, i].flatten(1)), dim=-1
                    )
                    for i in (1, 0)
                ],
                dim=-1,
            )
        forcing = torch.cat((next_month, next_log_co2), dim=-1)
        prediction = self.expand(self.reduce(state)) + self.forcing(forcing)
        return (
            prediction[:, : self.atmosphere_size].reshape(
                batch, self.nodes, self.atmosphere_channels
            ),
            prediction[:, self.atmosphere_size :].reshape(
                batch, self.nodes, self.ocean_channels
            ),
        )
