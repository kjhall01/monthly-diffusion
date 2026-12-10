"""Temporal memory of encoded climate states, in their saved diffusion units."""

import numpy as np
from workflows.analysis.latent_variance import calendar_co2_fit, predict_calendar_co2


def load_noise_calibration(run):
    """Read fitted timescales only if the selected AE weights/caches still match."""
    import json
    from pathlib import Path
    from monthly_diffusion.checkpoints import file_digest

    run = Path(run)
    path = run / "analysis/latent_memory/calibration.json"
    record = json.loads(path.read_text())
    if Path(record["source_run"]).resolve() != run.resolve():
        raise ValueError("Noise calibration belongs to different AEs")
    if record["treatment"] != "monthly_and_trend_removed":
        raise ValueError("Expected training monthly climatology + trend removal")
    timescales = []
    for component in ("atmosphere", "ocean"):
        fitted = record["components"][component]
        for filename, key in (
            ("model.pt", "model_digest"),
            ("setup.pt", "setup_digest"),
            ("latents.pt", "latent_cache_digest"),
        ):
            if file_digest(run / component / filename) != fitted[key]:
                raise ValueError(
                    f"{component}/{filename} changed after noise calibration"
                )
        tau, rho = fitted["tau_months"], fitted["rho1"]
        if not np.isfinite(tau) or tau <= 0 or not 0 < rho < 1:
            raise ValueError(f"Invalid calibrated timescale for {component}")
        np.testing.assert_allclose(np.exp(-1 / tau), rho, rtol=1e-12)
        timescales.append(tau)
    return tuple(timescales)


def anomaly_variants(values, months):
    """Training-period descriptive fits; fixed spatial structure always removed."""
    values = np.asarray(values, dtype=float)
    months = np.asarray(months)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite cached latents")
    monthly = np.stack([values[months == m].mean(0) for m in range(1, 13)])
    trend = np.linspace(-1, 1, len(values))
    beta = calendar_co2_fit(values, months, trend)
    fitted = predict_calendar_co2(beta, months, trend).reshape(values.shape)
    return {
        "seasonal_retained": values - values.mean(0),
        "monthly_removed": values - monthly[months - 1],
        "monthly_and_trend_removed": values - fitted,
    }


def correlation(series, lag=1, axis=None):
    """Cosine correlation of already centered temporal fluctuations."""
    series = np.asarray(series)
    x, y = (series, series) if lag == 0 else (series[:-lag], series[lag:])
    numerator = np.sum(x * y, axis=axis)
    denominator = np.sqrt(np.sum(x * x, axis=axis) * np.sum(y * y, axis=axis))
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator > 0,
    )


def equivalent_tau(rho):
    """Local AR(1) e-folding equivalent; negative rho is not a positive OU tau."""
    rho = np.asarray(rho, dtype=float)
    result = np.full_like(rho, np.nan)
    valid = (rho > 0) & (rho < 1)
    result[valid] = -1 / np.log(rho[valid])
    return result


def block_interval(series, repeats=500, block_months=36, seed=20261210):
    """Block bootstrap ORIGINAL adjacent-pair products, never synthetic joins.

    Conditional on the fitted AE and descriptive centering/trend. It does not
    quantify AE-training uncertainty, and preprocessing is not refitted.
    """
    flat = np.asarray(series).reshape(len(series), -1)
    x, y = flat[:-1], flat[1:]
    terms = np.column_stack(((x * y).sum(1), (x * x).sum(1), (y * y).sum(1)))
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        len(terms), size=(repeats, int(np.ceil(len(terms) / block_months)))
    )
    indices = ((starts[:, :, None] + np.arange(block_months)) % len(terms)).reshape(
        repeats, -1
    )[:, : len(terms)]
    sums = terms[indices].sum(1)
    rho = sums[:, 0] / np.sqrt(sums[:, 1] * sums[:, 2])
    bounds = np.quantile(rho, [0.025, 0.975])
    return bounds, equivalent_tau(bounds)


def weighted_quantiles(values, weights, quantiles=(0.1, 0.5, 0.9)):
    values, weights = np.asarray(values).ravel(), np.asarray(weights).ravel()
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    order = np.argsort(values[valid])
    v, w = values[valid][order], weights[valid][order]
    if not len(v):
        return np.full(len(quantiles), np.nan)
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(quantiles, cdf, v)
