"""Fit AR(1) noise memory; centering/trend removal NEVER changes model latents."""

import numpy as np


def calendar_co2_fit(values, months, forcing):
    """Fit 12 month intercepts plus one forcing slope, independently per feature.

    `forcing` can be physical ppm or log(CO2 / 280). No latent normalization is
    refitted. Return coefficients; callers control which dates enter the fit.
    """
    design = np.column_stack((np.eye(12)[np.asarray(months) - 1], forcing))
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(design).all():
        raise ValueError("Latent regression requires finite inputs")
    coefficients, _, rank, _ = np.linalg.lstsq(
        design, values.reshape(len(values), -1), rcond=None
    )
    if rank != 13:
        raise ValueError("Need all months and forcing variation within months")
    return coefficients


def predict_calendar_co2(coefficients, months, forcing):
    design = np.column_stack((np.eye(12)[np.asarray(months) - 1], forcing))
    return design @ coefficients


def load_noise_calibration(run):
    """Read fitted timescales only if the selected AE weights/caches still match."""
    import json
    from pathlib import Path
    from monthly_diffusion.checkpoints import file_digest, read_run

    run = Path(run)
    path = run / "calibration.json"
    if not path.exists():
        path = run / "analysis/latent_memory/calibration.json"
    record = json.loads(path.read_text())
    if record["training_period"] != read_run(run)["training_period"]:
        raise ValueError("Training period changed after noise calibration")
    # Content hashes, rather than absolute paths, permit transfer to Derecho.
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


def calibrate_noise(values, months):
    residual = anomaly_variants(values, months)["monthly_and_trend_removed"]
    rho = float(correlation(residual))
    tau = float(equivalent_tau(rho))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"Lag-one correlation {rho} has no positive AR(1) timescale")
    return rho, tau
