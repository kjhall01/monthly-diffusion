import numpy as np
import pandas as pd
import pytest
import xarray as xr

from workflows.analysis.recharge_variance import (
    band_variance,
    fixed_area_mean,
    lag_relationship,
    phase_flow,
)


def series(values):
    return xr.DataArray(
        values,
        dims=("member", "time"),
        coords=dict(
            member=np.arange(len(values)),
            time=pd.date_range(
                "1966-01-01", periods=np.asarray(values).shape[1], freq="MS"
            ),
        ),
    )


def test_band_power_partition_recovers_known_frequencies_and_amplitude():
    t = np.arange(360)
    # Three separated frequencies and amplitudes; each sinusoid has A²/2 power.
    wave = (
        2 * np.sin(2 * np.pi * t / 4)
        + 3 * np.sin(2 * np.pi * t / 12)
        + 4 * np.sin(2 * np.pi * t / 48)
    )
    field = (
        series(np.stack([wave, 2 * wave]))
        .expand_dims(lat=[0], lon=[0])
        .transpose("member", "time", "lat", "lon")
    )
    mask = xr.DataArray([[True]], dims=("lat", "lon"), coords=dict(lat=[0], lon=[0]))
    result = band_variance(field, mask)
    np.testing.assert_allclose(
        result.variance.sel(member=0).values.ravel()[:3], [2, 4.5, 8], atol=1e-8
    )
    np.testing.assert_allclose(
        result.variance.sel(member=1), 4 * result.variance.sel(member=0), atol=1e-8
    )
    np.testing.assert_allclose(result.variance.sum("band"), result.welch_total)


def test_missing_temporal_values_are_rejected_not_interpolated():
    field = (
        series(np.ones((2, 360)))
        .expand_dims(lat=[0], lon=[0])
        .transpose("member", "time", "lat", "lon")
    )
    field = field.copy(deep=True)
    field.values[0, 100, 0, 0] = np.nan
    mask = xr.DataArray([[True]], dims=("lat", "lon"), coords=dict(lat=[0], lon=[0]))
    with pytest.raises(ValueError, match="Missing spectral"):
        band_variance(field, mask)


def test_lag_sign_and_season_follow_driver_calendar():
    rng = np.random.default_rng(71)
    driver = series(rng.normal(size=(3, 120)))
    response = series(rng.normal(size=(3, 120)))
    response.values[:, 6:] = 3 * driver.values[:, :-6]
    result = lag_relationship(driver, response, lags=[-6, 0, 6], season="DJF")
    np.testing.assert_allclose(result.correlation.sel(lag=6), 1)
    np.testing.assert_allclose(result.slope.sel(lag=6), 3)
    selected = driver.time.isel(time=slice(0, -6))
    assert result.paired_months.sel(lag=6) == int((selected.dt.season == "DJF").sum())
    assert abs(float(result.correlation.sel(lag=-6).mean())) < 0.25


def test_phase_flow_preserves_amplitudes_and_rotation_without_member_boundaries():
    t = np.arange(360)
    # Heat leads SST by a quarter cycle: clockwise in (T,H) coordinates.
    temperature = series(
        np.stack([np.sin(2 * np.pi * t / 36), np.sin(2 * np.pi * t / 36) + 10])
    )
    heat = series(
        np.stack([np.cos(2 * np.pi * t / 36), np.cos(2 * np.pi * t / 36) - 10])
    )
    a = phase_flow(temperature, heat, 1, 1, np.linspace(-3, 3, 10))
    b = phase_flow(2 * temperature, 2 * heat, 1, 1, np.linspace(-3, 3, 10))
    assert a["count"].sum() == 2 * 359
    np.testing.assert_allclose(a.rotation, -np.sin(2 * np.pi / 36), atol=1e-12)
    np.testing.assert_allclose(b.covariance, 4 * a.covariance, atol=1e-12)
    # Member offsets must not create an artificial cross-member transition.
    np.testing.assert_allclose(a.covariance.values, np.eye(2) * 0.5, atol=1e-12)


def test_regional_mean_uses_wet_fraction_and_strict_support():
    field = xr.DataArray(
        [[1.0, 3.0, np.nan]],
        dims=("lat", "lon"),
        coords=dict(lat=[0], lon=[125, 135, 145]),
    )
    area = xr.DataArray([[1.0, 3.0, 0]], dims=field.dims, coords=field.coords)
    mask = area > 0
    assert fixed_area_mean(
        field, area, mask, (-5, 5), (120, 160)
    ).item() == pytest.approx(2.5)
    field.values[0, 0] = np.nan
    with pytest.raises(ValueError, match="Missing field"):
        fixed_area_mean(field, area, mask, (-5, 5), (120, 160))
