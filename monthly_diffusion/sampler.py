"""The release paired DPM-Solver++ 2M midpoint sampler and evaluation grids."""

from __future__ import annotations
from typing import Literal
import numpy as np
import torch

TIMESTEPS = (999, 674, 373, 120, 29, 6, 0)
SamplerMethod = Literal["dpmpp2m_midpoint"]


def refined_timesteps(subdivisions):
    """Subdivide every original t interval; retain all original evaluations."""
    original = np.asarray(TIMESTEPS)
    pieces = [
        np.linspace(left, right, subdivisions + 1)[:-1]
        for left, right in zip(original[:-1], original[1:])
    ]
    steps = np.rint(np.concatenate([*pieces, original[-1:]])).astype(int)
    if np.any(np.diff(steps) >= 0):
        raise ValueError("Refinement produced repeated diffusion timesteps")
    assert set(original).issubset(steps)
    return torch.from_numpy(steps)


def _schedule_value(
    head, step: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    timestep = step.expand(like.shape[0])
    return head.schedule(timestep, like)


def _lambda(alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    tiny = torch.finfo(alpha.dtype).tiny
    return torch.log(alpha.clamp_min(tiny)) - torch.log(sigma.clamp_min(tiny))


def _first_order_update(
    sample: torch.Tensor,
    data_prediction: torch.Tensor,
    *,
    alpha: torch.Tensor,
    sigma: torch.Tensor,
    alpha_next: torch.Tensor,
    sigma_next: torch.Tensor,
) -> torch.Tensor:
    noise_prediction = (sample - alpha * data_prediction) / sigma.clamp_min(
        torch.finfo(sample.dtype).tiny
    )
    return alpha_next * data_prediction + sigma_next * noise_prediction


def _dpmpp2m_update(
    sample: torch.Tensor,
    data_prediction: torch.Tensor,
    previous_data_prediction: torch.Tensor | None,
    *,
    alpha: torch.Tensor,
    sigma: torch.Tensor,
    alpha_next: torch.Tensor,
    sigma_next: torch.Tensor,
    previous_alpha: torch.Tensor | None,
    previous_sigma: torch.Tensor | None,
) -> torch.Tensor:
    """Apply one DPM-Solver++(2M) data-prediction update."""
    if previous_data_prediction is None:
        return _first_order_update(
            sample,
            data_prediction,
            alpha=alpha,
            sigma=sigma,
            alpha_next=alpha_next,
            sigma_next=sigma_next,
        )
    if previous_alpha is None or previous_sigma is None:
        raise ValueError("the previous schedule values are required for a 2M update")
    lambda_current = _lambda(alpha, sigma)
    lambda_next = _lambda(alpha_next, sigma_next)
    lambda_previous = _lambda(previous_alpha, previous_sigma)
    h = lambda_next - lambda_current
    h_previous = lambda_current - lambda_previous
    ratio = h_previous / h
    first_difference = (data_prediction - previous_data_prediction) / ratio
    expm1_negative_h = torch.expm1(-h)
    updated = (
        sigma_next / sigma * sample - alpha_next * expm1_negative_h * data_prediction
    )
    return updated - 0.5 * alpha_next * expm1_negative_h * first_difference


def _advance(
    sample: torch.Tensor,
    data_prediction: torch.Tensor,
    previous_data_prediction: torch.Tensor | None,
    *,
    head,
    step: torch.Tensor,
    next_step: torch.Tensor,
    previous_step: torch.Tensor | None,
    method: SamplerMethod,
) -> torch.Tensor:
    alpha, sigma = _schedule_value(head, step, sample)
    alpha_next, sigma_next = _schedule_value(head, next_step, sample)
    previous_alpha = previous_sigma = None
    if previous_step is not None:
        previous_alpha, previous_sigma = _schedule_value(head, previous_step, sample)
    return _dpmpp2m_update(
        sample,
        data_prediction,
        previous_data_prediction,
        alpha=alpha,
        sigma=sigma,
        alpha_next=alpha_next,
        sigma_next=sigma_next,
        previous_alpha=previous_alpha,
        previous_sigma=previous_sigma,
    )


def denoise_paired_with_timesteps(
    transition,
    forcings: torch.Tensor,
    atmosphere_history: torch.Tensor,
    ocean_history: torch.Tensor,
    *,
    timesteps: torch.Tensor,
    method: SamplerMethod,
    atmosphere_noise: torch.Tensor,
    ocean_noise: torch.Tensor,
    co2=None,
    co2_keep=None,
    guidance_scale=1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denoise both components together and return next-month latents.

    MDV1 rebuilds each head's context at every reverse-time step, so an
    atmospheric score sees the current ocean noisy state and vice versa.
    Terminal-noise construction remains outside this helper and the two AR(1)
    innovations are still independent.
    """
    if timesteps.ndim != 1 or timesteps.numel() < 2:
        raise ValueError(
            "timesteps must be a one-dimensional grid with at least two entries"
        )
    if not bool(torch.all(timesteps[:-1] > timesteps[1:])):
        raise ValueError("timesteps must be strictly descending")
    if int(timesteps[0]) != transition.diffusion_steps - 1 or int(timesteps[-1]) != 0:
        raise ValueError("timesteps must include both diffusion endpoints")
    batch_size = atmosphere_history.shape[0]
    expected_atmosphere_shape = (
        batch_size,
        transition.n_latent_tokens,
        transition.atmosphere_latent_channels,
    )
    expected_ocean_shape = (
        batch_size,
        transition.n_latent_tokens,
        transition.ocean_latent_channels,
    )
    if atmosphere_noise.shape != expected_atmosphere_shape:
        raise ValueError(
            f"atmosphere terminal noise has shape {tuple(atmosphere_noise.shape)}, expected {expected_atmosphere_shape}"
        )
    if ocean_noise.shape != expected_ocean_shape:
        raise ValueError(
            f"ocean terminal noise has shape {tuple(ocean_noise.shape)}, expected {expected_ocean_shape}"
        )
    atmosphere, ocean = (atmosphere_noise, ocean_noise)
    timesteps = timesteps.to(device=atmosphere.device)
    previous_atmosphere_data = previous_ocean_data = None
    previous_step = None
    for index, step in enumerate(timesteps):
        timestep = step.expand(batch_size)
        atmosphere_v = transition.atmosphere.predict_v(
            atmosphere,
            forcings,
            transition._atmosphere_context(atmosphere_history, ocean_history, ocean),
            timestep,
            co2=co2,
            co2_keep=co2_keep,
            guidance_scale=guidance_scale,
        )
        ocean_v = transition.ocean.predict_v(
            ocean,
            forcings,
            transition._ocean_context(ocean_history, atmosphere_history, atmosphere),
            timestep,
            co2=co2,
            co2_keep=co2_keep,
            guidance_scale=guidance_scale,
        )
        atmosphere_alpha, atmosphere_sigma = transition.atmosphere.schedule(
            timestep, atmosphere
        )
        ocean_alpha, ocean_sigma = transition.ocean.schedule(timestep, ocean)
        atmosphere_data = (
            atmosphere_alpha * atmosphere - atmosphere_sigma * atmosphere_v
        )
        ocean_data = ocean_alpha * ocean - ocean_sigma * ocean_v
        if index == timesteps.numel() - 1:
            result = (
                transition.atmosphere.sample_normalizer(atmosphere_data),
                transition.ocean.sample_normalizer(ocean_data),
            )
            return result
        next_step = timesteps[index + 1]
        atmosphere = _advance(
            atmosphere,
            atmosphere_data,
            previous_atmosphere_data,
            head=transition.atmosphere,
            step=step,
            next_step=next_step,
            previous_step=previous_step,
            method=method,
        )
        ocean = _advance(
            ocean,
            ocean_data,
            previous_ocean_data,
            head=transition.ocean,
            step=step,
            next_step=next_step,
            previous_step=previous_step,
            method=method,
        )
        previous_atmosphere_data = atmosphere_data
        previous_ocean_data = ocean_data
        previous_step = step
    raise AssertionError("unreachable sampler exit")
