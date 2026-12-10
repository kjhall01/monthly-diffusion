"""Exact forced-signal removal, finite ensembles and reuse of old raw indices."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from workflows.analysis.climate import internal_variability
from workflows.analysis.enso_diversity import regional_trajectory_anomalies
from workflows.analysis.enso_dynamics import BOXES
from workflows.analysis.ensemble_enso import (
    regional_ensemble_anomalies,
    restore_raw_boxes,
    compare_ensemble_enso,
    reference_ensemble_boxes,
)


def boxes():
    time = pd.date_range("1966-01", periods=120, freq="MS")
    t = np.arange(len(time))
    forced = 26 + 0.0008 * t * t + (1 + 0.01 * t) * np.sin(2 * np.pi * t / 12)
    wave = np.sin(2 * np.pi * t / 37)
    raw = xr.Dataset(
        {
            name: (("member", "time"), np.stack([forced + wave, forced - wave]))
            for name in BOXES
        },
        coords=dict(time=time, member=["r1", "r2"]),
    )
    return raw, wave


def test_ensemble_subtraction_removes_nonlinear_forcing_and_keeps_variability():
    raw, wave = boxes()
    anomalies, mean = regional_ensemble_anomalies(raw)
    for name in BOXES:
        xr.testing.assert_allclose(anomalies[name], internal_variability(raw[name]))
        np.testing.assert_allclose(
            anomalies[name].isel(member=0), np.sqrt(2) * wave, atol=1e-12
        )
    xr.testing.assert_allclose(mean, raw.mean("member"))
    single = raw.sel(member=["r1"])
    paired, _ = regional_ensemble_anomalies(single, ensemble=raw)
    xr.testing.assert_allclose(paired, anomalies.sel(member=["r1"]))
    with pytest.raises(ValueError, match="at least two"):
        regional_ensemble_anomalies(single)
    with pytest.raises(ValueError):
        regional_ensemble_anomalies(single, ensemble=raw.isel(time=slice(1, None)))
    invalid = raw.copy(deep=True)
    invalid.nino34[0, 5] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        regional_ensemble_anomalies(invalid)


def test_saved_fit_is_inverted_before_ensemble_subtraction():
    raw, _ = boxes()
    detrended, fit = regional_trajectory_anomalies(raw)
    restored = restore_raw_boxes(detrended, fit)
    xr.testing.assert_allclose(restored, raw, atol=1e-12)
    expected, _ = regional_ensemble_anomalies(raw)
    actual, _ = regional_ensemble_anomalies(restored)
    xr.testing.assert_allclose(actual, expected, atol=1e-12)


def test_comparison_preserves_amplitude_acf_and_guards_cached_inputs(tmp_path):
    raw, _ = boxes()
    mean = raw.mean("member")
    generated = mean + 3 * (raw - mean)
    args = dict(
        output=tmp_path,
        periods=((1966, 1970), (1971, 1975)),
        labels=dict(reference="Reference", model="Model"),
        colors=dict(reference="black", model="blue"),
        segment_months=24,
        max_lag=24,
        make_plots=False,
    )
    compare_ensemble_enso(dict(reference=raw, model=generated), **args)
    for period in ("1966-1970", "1971-1975"):
        a = xr.load_dataset(tmp_path / "enso" / period / "reference_statistics.nc")
        b = xr.load_dataset(tmp_path / "enso" / period / "model_statistics.nc")
        np.testing.assert_allclose(b.member_std, 3 * a.member_std, atol=1e-12)
        np.testing.assert_allclose(b.psd, 9 * a.psd, atol=1e-12)
        np.testing.assert_allclose(b.acf, a.acf, atol=1e-12)
        assert "ensemble mean" in b.attrs["anomaly_definition"]
    with pytest.raises(ValueError):
        compare_ensemble_enso(dict(reference=raw, model=generated + 1), **args)


def test_reference_cache_reads_all_members_and_fixed_support(tmp_path, monkeypatch):
    from workflows.analysis.archives import ClimateArchive

    dates = pd.date_range("1966-01", periods=24, freq="MS")
    paths = []
    for i in range(2):
        values = np.full((24, 3, 7), 25.0 + i)
        ds = xr.Dataset(
            dict(sst=(("time", "lat", "lon"), values)),
            coords=dict(
                time=dates,
                lat=[-5.0, 0.0, 5.0],
                lon=[160.0, 190.0, 210.0, 240.0, 270.0, 275.0, 280.0],
            ),
            attrs=dict(member_id=f"r{i+1}"),
        )
        ds.sst.attrs["units"] = "degC"
        path = tmp_path / f"member{i}.nc"
        ds.to_netcdf(path)
        paths.append(path)
    support = xr.ones_like(ds.sst.isel(time=0, drop=True), dtype=bool)
    output = tmp_path / "cache.nc"
    data = reference_ensemble_boxes(paths, support, (1966, 1967), output)
    np.testing.assert_allclose(data.nino34.sel(member="r1"), 25)
    np.testing.assert_allclose(data.nino34.sel(member="r2"), 26)

    def forbidden(*args, **kwargs):
        raise AssertionError("Completed box cache must not reread physical fields")

    monkeypatch.setattr(ClimateArchive, "read", forbidden)
    xr.testing.assert_identical(
        reference_ensemble_boxes(paths, support, (1966, 1967), output), data
    )
