"""The release reconstruction, KL, and three-step coupled diffusion objectives."""

from dataclasses import dataclass
import torch
from torch.nn import functional as F


def reconstruction_mse(prediction, target, latitudes):
    """MSE per variable, averaged over samples.

    For each sample/variable, cosine-latitude weights over finite target cells
    sum to one. Call .mean() on the result to give each variable equal weight.
    """
    valid = torch.isfinite(target)
    residual = torch.where(valid, prediction - torch.nan_to_num(target), 0.0)
    w = torch.cos(torch.deg2rad(latitudes.to(prediction))).clamp_min(0)[
        None, None, :, None
    ]
    denominator = (w * valid).sum((-2, -1))
    if (denominator == 0).any():
        raise ValueError("A reconstruction target has no valid cells")
    return ((w * residual.square()).sum((-2, -1)) / denominator).mean(0)


def standard_normal_kl(mean, log_variance):
    """KL of a diagonal Gaussian to N(0, I), MEAN over samples/nodes/channels.

    This is KL per latent coordinate, not the summed KL of a whole state.
    expm1 avoids cancellation near the unit-variance prior (log_variance = 0).
    """
    if mean.shape != log_variance.shape:
        raise ValueError("Posterior mean and log variance must have the same shape")
    return 0.5 * (mean.square() + torch.expm1(log_variance) - log_variance).mean()


@dataclass
class DiffusionLoss:
    atmosphere: torch.Tensor
    ocean: torch.Tensor
    loss_weight: float = 0.01

    @property
    def transition(self):
        """Unscaled validation score: equal weight per component and forecast step."""
        return ((self.atmosphere + self.ocean) / 2).mean()

    @property
    def total(self):
        return self.loss_weight * self.transition

    def metrics(self):
        values = {}
        for step in range(len(self.atmosphere)):
            values[f"atmosphere_transition_step{step+1}"] = self.atmosphere[step]
            values[f"ocean_transition_step{step+1}"] = self.ocean[step]
            values[f"transition_step{step+1}"] = (
                self.atmosphere[step] + self.ocean[step]
            ) / 2
        values["atmosphere_transition"] = self.atmosphere.mean()
        values["ocean_transition"] = self.ocean.mean()
        values["transition"], values["loss"] = self.transition, self.total
        return values


def loss_terms(
    model,
    a,
    o,
    calendar,
    ah,
    oh,
    *,
    t=None,
    noise_a=None,
    noise_o=None,
    co2=None,
    co2_keep=None,
):
    # Both components draw the same noise LEVEL, but independent noise FIELDS.
    t = model.atmosphere.prepare_timestep(t, a.shape[0], a.device)
    an, av, _ = model.atmosphere.diffuse(a, t, noise_a)
    on, ov, _ = model.ocean.diffuse(o, t, noise_o)
    ap = model.atmosphere(
        an,
        calendar,
        model._atmosphere_context(ah, oh, on),
        t,
        co2=co2,
        co2_keep=co2_keep,
    )
    op = model.ocean(
        on, calendar, model._ocean_context(oh, ah, an), t, co2=co2, co2_keep=co2_keep
    )
    al, ol = F.mse_loss(ap, av), F.mse_loss(op, ov)
    return {
        "transition": (al + ol) / 2,
        "atmosphere_transition": al,
        "ocean_transition": ol,
    }


def rollout_loss(
    model,
    atmosphere,
    ocean,
    months,
    *,
    co2,
    loss_weight=0.01,
    detach_history=False,
    match_rollout_noise=True,
):
    """Two observed histories followed by equally weighted forecast targets.

    Each window starts fresh independent component AR(1) chains. A month's draw
    corrupts its reference target AND seeds the sampled next history. Generated
    histories remain attached; only cross-component contexts are detached.
    The final month advances the noise chain even though no history is sampled.
    """
    if detach_history or not match_rollout_noise:
        raise ValueError(
            "This objective requires attached histories and matched AR(1) draws"
        )
    if (
        co2.shape != atmosphere.shape[:2]
        or not torch.isfinite(co2).all()
        or (co2 <= 0).any()
    ):
        raise ValueError("Supply positive CO2 ppm for every sequence month")
    if atmosphere.shape[:2] != ocean.shape[:2] or atmosphere.shape[1] < 3:
        raise ValueError("Expected aligned sequences with two histories and targets")
    ap, ac = atmosphere[:, 0], atmosphere[:, 1]
    op, oc = ocean[:, 0], ocean[:, 1]
    previous_noise = (None, None)
    atmosphere_losses, ocean_losses = [], []
    steps = atmosphere.shape[1] - 2
    keep = model.co2_keep_mask(atmosphere.shape[0], atmosphere.device)
    for step in range(steps):
        ah, oh = torch.cat((ac, ap), -1), torch.cat((oc, op), -1)
        calendar = torch.cat(
            (months[:, step + 1], months[:, step], months[:, step + 2]), -1
        )
        target_co2 = co2[:, step + 2]
        na, no = model.terminal_noise(ah, oh, previous_noise)
        terms = loss_terms(
            model,
            atmosphere[:, step + 2],
            ocean[:, step + 2],
            calendar,
            ah,
            oh,
            noise_a=na,
            noise_o=no,
            co2=target_co2,
            co2_keep=keep,
        )
        if step + 1 < steps:
            a, o, na, no = model.denoise(
                calendar,
                ah,
                oh,
                previous_noise=previous_noise,
                noise=(na, no),
                co2=target_co2,
                co2_keep=keep,
            )
            previous_noise = na, no
            ap, ac, op, oc = ac, a, oc, o
        atmosphere_losses.append(terms["atmosphere_transition"])
        ocean_losses.append(terms["ocean_transition"])
    return DiffusionLoss(
        torch.stack(atmosphere_losses), torch.stack(ocean_losses), loss_weight
    )
