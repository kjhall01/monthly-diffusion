import numpy as np
import pandas as pd
import pytest
import xarray as xr

from workflows.analysis.climate_modes import (
    coarse_field,
    ensemble_residual,
    fit_pdo,
    project_pdo,
    mode_statistics,
)
from workflows.analysis.lim_comparison import lagged_enso_maps


def test_coarsening_uses_fixed_wet_area_and_rejects_missing_wet_cell():
    coords = dict(
        time=pd.date_range("2000-01-01", periods=2, freq="MS"),
        lat=[20.0, 70.0],
        lon=[1.0, 2.0],
    )
    field = xr.DataArray(
        [[[1.0, 3.0], [5.0, np.nan]], [[1.0, np.nan], [5.0, np.nan]]],
        dims=("time", "lat", "lon"),
        coords=coords,
    )
    mask = xr.DataArray(
        [[True, True], [True, False]],
        dims=("lat", "lon"),
        coords={k: coords[k] for k in ("lat", "lon")},
    )
    coarse, area = coarse_field(field, mask, factor=2)
    a, b = np.cos(np.deg2rad([20, 70]))
    assert float(area.item()) == pytest.approx(2 * a + b)
    assert coarse.values[0, 0, 0] == pytest.approx((4 * a + 5 * b) / (2 * a + b))
    assert np.isnan(coarse.values[1, 0, 0])


def test_ensemble_removal_and_external_ae_mean_do_not_mix_members():
    data = xr.DataArray(
        [[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]],
        dims=("member", "time"),
        coords=dict(member=[1, 2, 3], time=[0, 1]),
    )
    anomaly = ensemble_residual(data)
    np.testing.assert_allclose(anomaly.mean("member"), 0)
    np.testing.assert_allclose(anomaly, (data - data.mean("member")) * np.sqrt(1.5))
    ae = data.isel(member=[0]).assign_coords(member=[99]) + 1
    paired = ensemble_residual(ae, reference=data)
    np.testing.assert_allclose(paired, (ae - data.mean("member")) * np.sqrt(1.5))
    assert paired.sizes["member"] == 1
    with pytest.raises(ValueError):
        ensemble_residual(ae)


def test_pdo_fixed_projection_recovers_amplitude_and_rejects_global_offset():
    rng = np.random.default_rng(31)
    lat, lon = np.arange(-65, 66, 10), np.arange(5, 360, 10)
    pattern = np.outer(np.cos(np.deg2rad(lat)), np.cos(np.deg2rad(lon - 250)))
    time = pd.date_range("1966-01-01", periods=120, freq="MS")
    amplitude = rng.normal(size=(4, 120))
    values = amplitude[..., None, None] * pattern
    field = xr.DataArray(
        values,
        dims=("member", "time", "lat", "lon"),
        coords=dict(member=range(4), time=time, lat=lat, lon=lon),
    )
    area = xr.ones_like(field.isel(member=0, time=0, drop=True)) * np.cos(
        np.deg2rad(field.lat)
    )
    support = xr.ones_like(area, dtype=bool)
    residual = ensemble_residual(field)
    basis = fit_pdo(residual, area, support)
    assert basis.attrs["explained_variance_fraction"] == pytest.approx(1)
    a = project_pdo(residual, basis)
    shifted = project_pdo(residual + 100, basis)
    doubled = project_pdo(2 * residual, basis)
    np.testing.assert_allclose(a, shifted, atol=1e-12)
    np.testing.assert_allclose(2 * a, doubled, atol=1e-12)
    region_weights = area.where(basis.support, 0)
    region_weights /= region_weights.sum()
    assert float(
        (basis.loading.fillna(0) ** 2 * region_weights).sum()
    ) == pytest.approx(1)


def test_positive_lag_means_field_follows_its_own_member_index():
    rng = np.random.default_rng(15)
    index = xr.DataArray(
        rng.normal(size=(3, 120)),
        dims=("member", "time"),
        coords=dict(
            member=range(3), time=pd.date_range("1966-01-01", periods=120, freq="MS")
        ),
    )
    values = rng.normal(size=(3, 120, 1, 1))
    values[:, 6:, 0, 0] = 2 * index.values[:, :-6]
    field = xr.DataArray(
        values,
        dims=("member", "time", "lat", "lon"),
        coords=dict(member=index.member, time=index.time, lat=[0], lon=[0]),
    )
    maps = lagged_enso_maps(field, index, [-6, 0, 6], remove_seasonal_trend=False)
    assert maps.slope.sel(lag=6).item() == pytest.approx(2)
    assert maps.correlation.sel(lag=6).item() == pytest.approx(1)
    assert abs(maps.correlation.sel(lag=-6).item()) < 0.2


def test_mode_statistics_retain_physical_units_and_member_temporal_axis():
    t = np.arange(360)
    values = np.stack(
        [np.sin(2 * np.pi * t / 28), 2 * np.sin(2 * np.pi * t / 28 + 0.7)]
    )
    index = xr.DataArray(
        values,
        dims=("member", "time"),
        coords=dict(
            member=[0, 1], time=pd.date_range("1966-01-01", periods=360, freq="MS")
        ),
        attrs=dict(units="m/s"),
    )
    result = mode_statistics(index, np.linspace(-3, 3, 100), 0.1)
    np.testing.assert_allclose(result.member_std, index.std("time"))
    assert result.attrs["units"] == "m/s"
    assert "degC" not in str(result.attrs)
    assert result.acf.sel(lag_months=14).max() < -0.9
