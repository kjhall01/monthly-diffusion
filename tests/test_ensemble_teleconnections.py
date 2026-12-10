"""Exact ensemble subtraction, lag direction, and intercept-only regression."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from workflows.analysis.ensemble_enso import ensemble_field_anomalies
from workflows.analysis.lim_comparison import lagged_enso_maps


def test_lagged_ensemble_maps_match_explicit_ols_without_seasonal_removal():
    rng = np.random.default_rng(121)
    months, members = 120, 5
    time = pd.date_range("1966-01", periods=months, freq="MS")
    t = np.arange(months)
    # Member-dependent calendar cycles remain after removing the shared forcing.
    x = rng.normal(size=(members, months)) + np.arange(members)[:, None] * np.sin(
        t / 6 * np.pi
    )
    x += 10 * np.cos(t / 6 * np.pi) + 0.01 * t**2
    y = rng.normal(size=(members, months, 1, 2)) * 0.05
    y[:, 3:, 0, 0] += 2.7 * x[:, :-3]
    y += (30 * np.sin(t / 6 * np.pi) + 0.07 * t**2)[None, :, None, None]
    y[2, 23, 0, 1] = np.nan
    index = xr.DataArray(
        x, dims=("member", "time"), coords=dict(member=np.arange(members), time=time)
    )
    field = xr.DataArray(
        y,
        dims=("member", "time", "lat", "lon"),
        coords=dict(member=index.member, time=time, lat=[0], lon=[0, 180]),
    )
    z = ensemble_field_anomalies(field.chunk(time=13))
    ix = ensemble_field_anomalies(index)
    result = lagged_enso_maps(
        z, ix, [-3, 0, 3], block_months=17, remove_seasonal_trend=False
    )
    for lag in (-3, 0, 3):
        p = np.arange(max(0, lag), min(months, months + lag))
        a, b = ix.values[:, p - lag], z.isel(lat=0, lon=0).values[:, p]
        a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        slope = (a * b).sum() / (a * a).sum()
        corr = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
        np.testing.assert_allclose(result.slope.sel(lag=lag)[0, 0], slope, atol=1e-10)
        np.testing.assert_allclose(
            result.correlation.sel(lag=lag)[0, 0], corr, atol=1e-10
        )
        assert np.isnan(result.slope.sel(lag=lag)[0, 1])
    assert abs(float(result.slope.sel(lag=3)[0, 0]) - 2.7) < 0.01
    assert "intercept only" in result.attrs["nuisance"]


def test_paired_ae_uses_reference_mean_and_preserves_reconstruction_error():
    dates = pd.date_range("2000-01", periods=36, freq="MS")
    ref = xr.DataArray(
        np.arange(108).reshape(3, 36),
        dims=("member", "time"),
        coords=dict(member=["r1", "r2", "r3"], time=dates),
    )
    ae = ref.sel(member="r1", drop=True) + 2
    result = ensemble_field_anomalies(ae, ensemble=ref)
    expected = (ae - ref.mean("member")) * np.sqrt(1.5)
    xr.testing.assert_allclose(result.isel(member=0, drop=True), expected)
    with pytest.raises(ValueError, match="at least two"):
        ensemble_field_anomalies(ae)
    with pytest.raises(ValueError):
        ensemble_field_anomalies(ae.isel(time=slice(1, None)), ensemble=ref)
