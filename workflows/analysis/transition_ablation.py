"""Matched terminal noise, latent trajectories and variability summaries."""

import hashlib
import numpy as np
import pandas as pd
import torch
from monthly_diffusion.diffusion import (
    TIMESTEPS,
    ar1_noise,
    denoise_paired_with_timesteps,
)
from workflows.analysis.latent_variance import (
    temporal_variance_fields,
    temporal_spectrum,
)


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


def terminal_noise_sequence(
    model, months, members, seed, *, atmosphere_tau=None, ocean_tau=None
):
    """Create reproducible terminal noise from paired Gaussian innovations.

    Optional timescale overrides are diagnostic only: they do not change the
    model or its checkpoint. Zero gives independent unit-Gaussian monthly noise.
    Keeping the seed and array shapes fixed preserves every underlying draw.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    previous = [None, None]
    sequences = [[], []]
    for _ in range(months):
        for i, (channels, tau) in enumerate(
            (
                (
                    model.atmosphere_latent_channels,
                    model.atmosphere_tau if atmosphere_tau is None else atmosphere_tau,
                ),
                (
                    model.ocean_latent_channels,
                    model.ocean_tau if ocean_tau is None else ocean_tau,
                ),
            )
        ):
            innovation = torch.randn(
                members, model.n_latent_tokens, channels, generator=generator
            )
            noise = ar1_noise(
                innovation, previous[i], tau_months=tau, innovation=innovation
            )
            sequences[i].append(noise)
            previous[i] = noise
    values = [torch.stack(sequence) for sequence in sequences]
    digest = hashlib.sha256(
        b"".join(value.numpy().tobytes() for value in values)
    ).hexdigest()
    return values, digest


@torch.no_grad()
def compare_histories(model, observed, calendar, noises, steps, *, report=print):
    """Run free AR and observed-history forecasts with identical terminal noise.

    observed is chronological and includes the two initialization months.
    Each sample is retained in diffusion coordinates; no AEs are constructed.
    """
    model.eval()
    device = next(model.parameters()).device
    members = noises[0].shape[1]
    count = noises[0].shape[0]
    assert len(observed[0]) == len(observed[1]) == count + 2
    history = [
        value[:2].flip(0)[None].expand(members, -1, -1, -1).clone().to(device)
        for value in observed
    ]
    generated = [[[], []], [[], []]]
    for index in range(count):
        contexts = []
        for values, past in zip(observed, history):
            reference = (
                torch.cat((values[index + 1], values[index]), dim=-1)[None]
                .expand(members, -1, -1)
                .to(device)
            )
            free = torch.cat((past[:, 0], past[:, 1]), dim=-1)
            contexts.append(torch.cat((free, reference)))
        forcing = (
            torch.cat((calendar[index + 1], calendar[index], calendar[index + 2]))[None]
            .expand(2 * members, -1)
            .to(device)
        )
        candidates = denoise_paired_with_timesteps(
            model,
            forcing,
            *contexts,
            timesteps=steps.to(device),
            method="dpmpp2m_midpoint",
            atmosphere_noise=noises[0][index].to(device).repeat(2, 1, 1),
            ocean_noise=noises[1][index].to(device).repeat(2, 1, 1),
        )
        for component, value in enumerate(candidates):
            if not torch.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite rollout at month {index+1}")
            free, reference = value[:members], value[members:]
            generated[0][component].append(free.cpu())
            generated[1][component].append(reference.cpu())
            history[component] = torch.stack((free, history[component][:, 0]), dim=1)
        if (index + 1) % 60 == 0 or index + 1 == count:
            report(
                f"  {len(steps)} evaluations: completed {index+1}/{count} months",
                flush=True,
            )
    return {
        mode: {
            component: torch.stack(values).numpy()
            for component, values in zip(("atmosphere", "ocean"), parts)
        }
        for mode, parts in zip(("free", "observed_history"), generated)
    }


def variability_summary(values, dates):
    """One member's own calendar/trend removed; do not subtract ensemble mean."""
    dates = pd.DatetimeIndex(dates)
    fields, residual = temporal_variance_fields(
        values, dates.month.to_numpy(), np.linspace(-1, 1, len(dates))
    )
    freq, power = temporal_spectrum(residual)
    x, y = residual[:-1], residual[1:]
    metrics = {
        name: float(fields[name].mean())
        for name in ("total", "seasonal", "residual", "monthly_increment")
    }
    metrics["lag1"] = float(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y)))
    metrics["power_2_7_year"] = float(power[(freq >= 1 / 7) & (freq <= 1 / 2)].sum())
    metrics["power_2_12_month"] = float(power[(freq > 1) & (freq <= 6)].sum())
    return metrics


def comparison_rows(cases, observed, dates, *, skip_years=5):
    """Compare per-member temporal variance with the same observed period."""
    rows = []
    dates = pd.DatetimeIndex(dates)
    windows = [("full", 0), ("after_spinup", 12 * skip_years)]
    if len(dates) > 240:
        windows.append(("last_20_years", len(dates) - 240))
    for window, start in windows:
        for component, reference in observed.items():
            truth = variability_summary(reference[start:], dates[start:])
            for case, data in cases.items():
                for mode, components in data.items():
                    values = components[component]
                    for member in range(values.shape[1]):
                        metrics = variability_summary(
                            values[start:, member], dates[start:]
                        )
                        for metric, value in metrics.items():
                            rows.append(
                                dict(
                                    case=case,
                                    history=mode,
                                    component=component,
                                    member=member,
                                    window=window,
                                    metric=metric,
                                    reference=truth[metric],
                                    value=value,
                                    ratio=value / truth[metric],
                                    start=str(dates[start])[:10],
                                    end=str(dates[-1])[:10],
                                )
                            )
    return pd.DataFrame(rows)
