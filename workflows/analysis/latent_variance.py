"""Descriptive temporal variance in the saved diffusion latent coordinates."""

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


def partition_latent_variance(values, months, forcing):
    """Nested OLS: temporal mean -> calendar -> calendar plus forcing.

    Fractions sum to one relative to temporal variance after removing each
    node/channel's time mean. The CO2 increment is conditional on calendar.
    The remainder includes internal variability AND unmodeled forced changes;
    this single-member association is not a causal variance decomposition.
    """
    values = np.asarray(values, dtype=np.float64)
    months = np.asarray(months)
    flat = values.reshape(len(values), -1)
    temporal = np.mean((flat - flat.mean(axis=0)) ** 2)
    monthly_means = np.stack([flat[months == m].mean(axis=0) for m in range(1, 13)])
    calendar_residual = flat - monthly_means[months - 1]
    after_calendar = np.mean(calendar_residual**2)
    coefficients = calendar_co2_fit(values, months, forcing)
    residual = flat - predict_calendar_co2(coefficients, months, forcing)
    remainder = np.mean(residual**2)
    # The normalizer pools time and nodes per channel. A static spatial pattern
    # can consume that pooled variance without being temporal variability.
    pooled = np.var(values, axis=(0, 1)).mean()
    result = dict(
        temporal_variance=float(temporal),
        pooled_variance=float(pooled),
        static_spatial_percent_of_pooled=float(100 * (pooled - temporal) / pooled),
        seasonal_percent=float(100 * (temporal - after_calendar) / temporal),
        co2_associated_percent=float(100 * (after_calendar - remainder) / temporal),
        residual_percent=float(100 * remainder / temporal),
    )
    return result, coefficients


def temporal_variance_fields(values, months, forcing):
    """Variance at each node/channel, without changing latent normalization.

    Calendar and trend fits use only the supplied period and series. The
    residual is a descriptive anomaly, not isolated internal variability.
    Also return linear-detrended anomalies for lag and frequency diagnostics.
    """
    values = np.asarray(values, dtype=np.float64)
    months = np.asarray(months)
    if values.ndim != 3 or len(values) != len(months):
        raise ValueError("Expected (time, node, channel) and one month per time")
    flat = values.reshape(len(values), -1)
    calendar = np.eye(12)[months - 1]
    if not np.isfinite(flat).all() or np.linalg.matrix_rank(calendar) != 12:
        raise ValueError("Need finite latents and all twelve calendar months")
    monthly_means = np.stack([flat[months == m].mean(0) for m in range(1, 13)])
    anomalies = flat - monthly_means[months - 1]
    trend = np.linspace(-1, 1, len(values))
    trend_coefficients = calendar_co2_fit(values, months, trend)
    residual = flat - predict_calendar_co2(trend_coefficients, months, trend)
    forcing_coefficients = calendar_co2_fit(values, months, forcing)
    forcing_residual = flat - predict_calendar_co2(
        forcing_coefficients, months, forcing
    )
    total = np.var(flat, axis=0)
    deseasonalized = np.mean(anomalies**2, axis=0)
    detrended = np.mean(residual**2, axis=0)
    fields = dict(
        total=total,
        seasonal=total - deseasonalized,
        deseasonalized=deseasonalized,
        trend_associated=deseasonalized - detrended,
        residual=detrended,
        residual_log_co2=np.mean(forcing_residual**2, axis=0),
        monthly_increment=np.mean(np.diff(residual, axis=0) ** 2, axis=0),
    )
    return {
        name: field.reshape(values.shape[1:]) for name, field in fields.items()
    }, residual.reshape(values.shape)


def temporal_spectrum(residual):
    """One-sided variance per Fourier bin; summing bins recovers mean variance.

    Inputs are consecutive monthly anomalies. Equal node/channel weighting is
    intentional: all comparisons use the same saved diffusion coordinates.
    """
    residual = np.asarray(residual, dtype=np.float64)
    flat = residual.reshape(len(residual), -1)
    flat = flat - flat.mean(0)
    power = np.mean(abs(np.fft.rfft(flat, axis=0)) ** 2, axis=1) / len(flat) ** 2
    if len(flat) % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2
    return np.fft.rfftfreq(len(flat), d=1 / 12), power
