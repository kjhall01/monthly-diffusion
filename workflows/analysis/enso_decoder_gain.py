"""ENSO readouts and decoder interventions; never change a trained model.

Calendar/forcing residualization here is for fitting a diagnostic readout only.
The official rollout ENSO statistics still remove the time-matched ensemble mean.
"""

from itertools import permutations
import numpy as np
import torch


def calendar_forcing(months, ppm):
    months = np.asarray(months, dtype=int)
    return np.column_stack((np.eye(12)[months - 1], np.log(np.asarray(ppm) / 280)))


def readout_features(values, months, seasonal):
    """Keep coordinates fixed; optionally allow a smoothly rotating annual readout."""
    values = np.asarray(values, dtype=float)
    flat = values.reshape(len(values), -1)
    if not seasonal:
        return flat
    angle = 2 * np.pi * (np.asarray(months) - 1) / 12
    return np.concatenate(
        (flat, flat * np.sin(angle)[:, None], flat * np.cos(angle)[:, None]), axis=1
    )


def fit_readout(values, target, months, ppm, years, *, seasonal=False):
    """Select ridge strength with five blocked year folds and a one-year gap.

    Fit both predictor and target nuisance regressions inside each fold. The
    returned CV score is used for selection; separate held-out years are needed
    for an independent assessment. No future observations enter this fit.
    """
    x = torch.tensor(readout_features(values, months, seasonal), dtype=torch.float64)
    y = torch.tensor(np.asarray(target)[:, None], dtype=torch.float64)
    d = torch.tensor(calendar_forcing(months, ppm), dtype=torch.float64)
    penalties = torch.logspace(-2, 4, 13, dtype=torch.float64)
    prediction = torch.full((len(penalties), len(y)), torch.nan, dtype=y.dtype)
    truth = torch.full((len(y),), torch.nan, dtype=y.dtype)
    years = np.asarray(years)
    for block in np.array_split(np.unique(years), 5):
        test = np.isin(years, block)
        train = (years < block[0] - 1) | (years > block[-1] + 1)
        bx = torch.linalg.lstsq(d[train], x[train]).solution
        by = torch.linalg.lstsq(d[train], y[train]).solution
        xr, yr = x - d @ bx, y - d @ by
        u, singular, vh = torch.linalg.svd(xr[train], full_matrices=False)
        projection = u.T @ yr[train]
        cross = xr[test] @ vh.T
        for i, penalty in enumerate(penalties):
            prediction[i, test] = (
                cross
                @ ((singular / (singular.square() + penalty))[:, None] * projection)
            )[:, 0]
        truth[test] = yr[test, 0]
    if not torch.isfinite(prediction).all():
        raise ValueError("Incomplete blocked readout predictions")
    selected = int((prediction - truth[None]).square().mean(1).argmin())
    bx = torch.linalg.lstsq(d, x).solution
    by = torch.linalg.lstsq(d, y).solution
    xr, yr = x - d @ bx, y - d @ by
    u, singular, vh = torch.linalg.svd(xr, full_matrices=False)
    weights = vh.T @ (
        (singular / (singular.square() + penalties[selected]))[:, None] * (u.T @ yr)
    )
    return dict(
        seasonal=seasonal,
        predictor_nuisance=bx.numpy(),
        target_nuisance=by.numpy(),
        weights=weights.numpy(),
        penalty=float(penalties[selected]),
        cv_prediction=prediction[selected].numpy(),
        cv_target=truth.numpy(),
    )


def predict_readout(probe, values, months, ppm):
    x = readout_features(values, months, probe["seasonal"])
    d = calendar_forcing(months, ppm)
    return ((x - d @ probe["predictor_nuisance"]) @ probe["weights"])[:, 0]


def fit_enso_direction(values, target, months, ppm):
    """Training latent change associated with +1°C ENSO, varying smoothly by month."""
    x = np.asarray(values).reshape(len(values), -1)
    d = calendar_forcing(months, ppm)
    y = np.asarray(target)
    anomaly = y - d @ np.linalg.lstsq(d, y, rcond=None)[0]
    angle = 2 * np.pi * (np.asarray(months) - 1) / 12
    design = np.column_stack(
        (d, anomaly, anomaly * np.sin(angle), anomaly * np.cos(angle))
    )
    beta = np.linalg.lstsq(design, x, rcond=None)[0][-3:]
    calendar = 2 * np.pi * np.arange(12) / 12
    return (
        np.column_stack((np.ones(12), np.sin(calendar), np.cos(calendar))) @ beta
    ).reshape(12, *np.asarray(values).shape[1:])


def ensemble_index(values):
    """[time, member] -> exact ensemble-mean residuals with finite-N correction."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Need at least two members for ensemble-mean removal")
    return (values - values.mean(axis=1, keepdims=True)) * np.sqrt(
        values.shape[1] / (values.shape[1] - 1)
    )


def log_variance_contributions(cube):
    """Order-averaged factorial contrasts, not causal attribution of model training.

    Axes are latent background, latent fluctuations, decoder CO2 (past/future).
    Interactions are shared across factors; contributions sum to log(Vfff/Vhhh).
    """
    values = np.log(np.asarray(cube, dtype=float))
    if values.shape != (2, 2, 2) or not np.isfinite(values).all():
        raise ValueError("Need eight positive finite variances")
    contributions = np.zeros(3)
    for ordering in permutations(range(3)):
        state = [0, 0, 0]
        for factor in ordering:
            before = values[tuple(state)]
            state[factor] = 1
            contributions[factor] += (values[tuple(state)] - before) / 6
    np.testing.assert_allclose(contributions.sum(), values[1, 1, 1] - values[0, 0, 0])
    return contributions
