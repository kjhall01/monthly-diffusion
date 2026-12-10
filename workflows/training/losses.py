"""Physical reconstruction and latent rollout objectives used by training scripts."""

from dataclasses import dataclass
from math import isfinite
import torch
from torch.nn import functional as F
from monthly_diffusion.diffusion import Coupling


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


def diffusion_loss(model, z, calendar, history, *, t=None, noise=None):
    noisy, target, t = model.diffuse(z, t, noise)
    return F.mse_loss(model(noisy, calendar, history, t), target)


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
    atmosphere_condition=None,
    co2=None,
    co2_keep=None,
    co2_history=None,
):
    t = model.atmosphere.prepare_timestep(t, a.shape[0], a.device)
    if getattr(model, "co2_background", False):
        # Different forcing for each history and target month; do not detach B.
        ah = model.atmosphere_background.history_residual(ah, co2_history)
        oh = model.ocean_background.history_residual(oh, co2_history)
        a = model.atmosphere_background.residual(a, co2)
        o = model.ocean_background.residual(o, co2)
    # Histories stay in state coordinates. Only the targets/noisy candidates
    # become standardized increments when that prediction mode is selected.
    if getattr(model, "predict_increments", False):
        a, o = model.diffusion_targets(a, o, ah, oh)
    an, av, _ = model.atmosphere.diffuse(a, t, noise_a)
    on, ov, _ = model.ocean.diffuse(o, t, noise_o)
    if model.coupling == Coupling.ATMOSPHERE_FIRST and atmosphere_condition is None:
        raise ValueError(
            "Atmosphere-first loss requires a GENERATED atmosphere, not its target"
        )
    ao = an if model.coupling == Coupling.JACOBI else atmosphere_condition
    ap = model.atmosphere(
        an,
        calendar,
        model._atmosphere_context(ah, oh, on),
        t,
        co2=co2,
        co2_keep=co2_keep,
    )
    op = model.ocean(
        on, calendar, model._ocean_context(oh, ah, ao), t, co2=co2, co2_keep=co2_keep
    )
    al, ol = F.mse_loss(ap, av), F.mse_loss(op, ov)
    return {
        "transition": (al + ol) / 2,
        "atmosphere_transition": al,
        "ocean_transition": ol,
    }


@dataclass
class DiffusionLoss:
    """One loss per forecast month, plus the scalar used for backpropagation."""

    atmosphere: torch.Tensor
    ocean: torch.Tensor
    loss_weight: float = 0.01
    co2: torch.Tensor | None = None
    co2_ppm_mse: torch.Tensor | None = None
    co2_loss_weight: float = 1.0
    step_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.step_weights is not None:
            self.step_weights = tuple(float(w) for w in self.step_weights)
            if (
                len(self.step_weights) != len(self.atmosphere)
                or any(not isfinite(w) or w < 0 for w in self.step_weights)
                or not 0 < sum(self.step_weights) < float("inf")
            ):
                raise ValueError(
                    "Supply one finite, nonnegative weight per forecast month, with positive sum"
                )

    @property
    def transition(self):
        return ((self.atmosphere + self.ocean) / 2).mean()

    @property
    def weighted_transition(self):
        """Horizon-weighted MSE; normalize weights to preserve the loss scale."""
        if self.step_weights is None:
            return self.transition
        weights = self.atmosphere.new_tensor(self.step_weights)
        return (((self.atmosphere + self.ocean) / 2) * (weights / weights.sum())).sum()

    @property
    def total(self):
        loss = self.loss_weight * self.weighted_transition
        if self.co2 is not None:
            loss = loss + self.co2_loss_weight * self.co2.mean()
        return loss

    def metrics(self):
        # CSV names are kept stable for existing analysis scripts.
        values = {}
        for step in range(len(self.atmosphere)):
            values[f"atmosphere_transition_step{step + 1}"] = self.atmosphere[step]
            values[f"ocean_transition_step{step + 1}"] = self.ocean[step]
            values[f"transition_step{step + 1}"] = (
                self.atmosphere[step] + self.ocean[step]
            ) / 2
        values["atmosphere_transition"] = self.atmosphere.mean()
        values["ocean_transition"] = self.ocean.mean()
        values["transition"] = self.transition
        if self.step_weights is not None:
            values["weighted_transition"] = self.weighted_transition
        values["loss"] = self.total
        if self.co2 is not None:
            values["co2_loss"] = self.co2.mean()
            values["co2_rmse_ppm"] = self.co2_ppm_mse.mean().sqrt()
            for step in range(len(self.co2)):
                values[f"co2_rmse_ppm_step{step + 1}"] = self.co2_ppm_mse[step].sqrt()
        return values


def rollout_loss(
    model,
    atmosphere,
    ocean,
    months,
    *,
    co2=None,
    loss_weight=0.01,
    co2_loss_weight=1.0,
    detach_history=False,
    match_rollout_noise=False,
    step_weights=None,
):
    """Score observed targets while feeding generated forecasts into later histories.

    Inputs are chronological: previous month, current month, forecast targets.
    Components have equal weight. Forecast months are equally weighted unless
    step_weights is supplied; these weights are divided by their sum.
    detach_history keeps the generated inputs, but prevents later losses from
    changing earlier generated samples through backpropagation.
    match_rollout_noise uses one fresh AR(1) chain per component/window for
    BOTH target corruption (including its v target) and sampled histories.
    The final loss month advances that chain even though no history is sampled.
    Diffusion levels remain randomly drawn; nothing is fixed across epochs.
    """
    atmos_previous, atmos_current = atmosphere[:, 0], atmosphere[:, 1]
    ocean_previous, ocean_current = ocean[:, 0], ocean[:, 1]
    previous_noise = (None, None)
    atmosphere_losses, ocean_losses = [], []
    co2_losses, co2_ppm_errors = [], []
    steps = atmosphere.shape[1] - 2
    background = getattr(model, "co2_background", False)
    if model.condition_on_co2 or background:
        if co2 is None or co2.shape != atmosphere.shape[:2]:
            raise ValueError("Supply CO2 ppm for every month of each latent sequence")
        if not torch.isfinite(co2).all() or (co2 <= 0).any():
            raise ValueError("CO2 must be positive and finite")
    prognostic_co2 = getattr(model, "prognostic_co2", False)
    if prognostic_co2:
        co2_history = co2[:, :2]
    # Reuse the same decision in losses AND generated histories. Redrawing it
    # inside the solver would mix conditional and null trajectories during fit.
    co2_keep = model.co2_keep_mask(atmosphere.shape[0], atmosphere.device)
    for step in range(steps):
        target_co2 = None if co2 is None else co2[:, step + 2]
        background_inputs = (
            {"co2_history": co2[:, step : step + 2]} if background else {}
        )
        atmosphere_history = torch.cat((atmos_current, atmos_previous), dim=-1)
        ocean_history = torch.cat((ocean_current, ocean_previous), dim=-1)
        calendar = torch.cat(
            (months[:, step + 1], months[:, step], months[:, step + 2]), dim=-1
        )
        if prognostic_co2:
            predicted_co2 = model.predict_co2(
                co2_history, atmosphere_history, ocean_history, calendar
            )
            # Score forecast concentration errors in units of a typical monthly
            # log increment. Later steps use predictions, never observed future CO2.
            error = (
                torch.log(predicted_co2) - torch.log(target_co2)
            ) / model.co2_predictor.increment_std
            co2_losses.append(error.square().mean())
            co2_ppm_errors.append((predicted_co2 - target_co2).square().mean())
            co2_history = torch.stack((co2_history[:, 1], predicted_co2), dim=1)
            # Physical supervision alone trains the CO2 head. The denoisers see
            # its predictions, but cannot turn CO2 into an arbitrary hidden code.
            target_co2 = predicted_co2.detach()
        noise_a, noise_o = None, None
        if match_rollout_noise or model.coupling == Coupling.ATMOSPHERE_FIRST:
            noise_a, noise_o = model.terminal_noise(
                atmosphere_history, ocean_history, previous_noise
            )
        if model.coupling == Coupling.ATMOSPHERE_FIRST:
            predicted_atmosphere = model.atmosphere.denoise(
                calendar,
                model._atmosphere_context(atmosphere_history, ocean_history),
                noise_a,
                timesteps=model.sampler_timesteps,
                co2=target_co2,
                co2_keep=co2_keep,
            )
            result = loss_terms(
                model,
                atmosphere[:, step + 2],
                ocean[:, step + 2],
                calendar,
                atmosphere_history,
                ocean_history,
                atmosphere_condition=predicted_atmosphere,
                noise_a=noise_a if match_rollout_noise else None,
                noise_o=noise_o if match_rollout_noise else None,
                co2=target_co2,
                co2_keep=co2_keep,
            )
            if step + 1 < steps:
                predicted_ocean = model.ocean.denoise(
                    calendar,
                    model._ocean_context(
                        ocean_history, atmosphere_history, predicted_atmosphere
                    ),
                    noise_o,
                    timesteps=model.sampler_timesteps,
                    co2=target_co2,
                    co2_keep=co2_keep,
                )
                previous_noise = noise_a, noise_o
        else:
            result = loss_terms(
                model,
                atmosphere[:, step + 2],
                ocean[:, step + 2],
                calendar,
                atmosphere_history,
                ocean_history,
                noise_a=noise_a,
                noise_o=noise_o,
                co2=target_co2,
                co2_keep=co2_keep,
                **background_inputs,
            )
            if step + 1 < steps:
                predicted_atmosphere, predicted_ocean, noise_a, noise_o = model.denoise(
                    calendar,
                    atmosphere_history,
                    ocean_history,
                    previous_noise=previous_noise,
                    noise=(noise_a, noise_o) if match_rollout_noise else None,
                    co2=target_co2,
                    co2_keep=co2_keep,
                    **background_inputs,
                )
                previous_noise = noise_a, noise_o
        atmosphere_losses.append(result["atmosphere_transition"])
        ocean_losses.append(result["ocean_transition"])
        if step + 1 < steps:
            if detach_history:
                predicted_atmosphere = predicted_atmosphere.detach()
                predicted_ocean = predicted_ocean.detach()
            atmos_previous, atmos_current = atmos_current, predicted_atmosphere
            ocean_previous, ocean_current = ocean_current, predicted_ocean
    return DiffusionLoss(
        torch.stack(atmosphere_losses),
        torch.stack(ocean_losses),
        loss_weight,
        torch.stack(co2_losses) if prognostic_co2 else None,
        torch.stack(co2_ppm_errors) if prognostic_co2 else None,
        co2_loss_weight,
        step_weights,
    )
