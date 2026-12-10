"""Small readouts for elapsed-time controls; no training or model fitting."""

import json
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import torch
import xarray as xr

from monthly_diffusion.checkpoints import file_digest, load_checkpoint
from monthly_diffusion.rollout import fixed_rng, rng_state, Forecast, co2_values
from workflows.analysis.indices import regional_mean
from workflows.analysis.enso_dynamics import BOXES
from workflows.analysis.spatial import weighted_mean


def check_reconstruction(run, forcing):
    """Require caches encoded at each state's actual CO2, with selected weights."""
    run = Path(run)
    record = json.loads((run / "ae_reconstruction/reconstruction.json").read_text())
    for component in ("atmosphere", "ocean"):
        for filename in ("model.pt", "setup.pt"):
            if record["models"][component][filename] != file_digest(
                run / component / filename
            ):
                raise ValueError(
                    "AE reconstruction belongs to different selected weights"
                )
    dates = xr.DataArray(np.array(record["times"], dtype="datetime64[ns]"), dims="time")
    np.testing.assert_allclose(
        record["co2_ppm"], co2_values(forcing, dates), rtol=0, atol=0
    )
    if record["latent_coordinates"] != "fixed_transition_normalized":
        raise ValueError("Expected saved transition-normalized latents")
    return record


def read_ae_latents(run, year):
    """Read only the small latent arrays from a completed yearly AE shard."""
    with xr.open_zarr(
        Path(run) / f"ae_reconstruction/year-{year}.zarr", chunks=None
    ) as ds:
        result = []
        for component in ("atmosphere", "ocean"):
            z = (
                ds[component + "_latent"]
                .drop_vars(["co2", "encoder_co2", "decoder_co2"], errors="ignore")
                .rename({component + "_channel": "channel"})
                .load()
            )
            if z.attrs.get("coordinate_system") != "fixed_transition_normalized":
                raise ValueError("Unexpected latent coordinate system")
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite cached latent")
            result.append(z)
    expected = pd.date_range(f"{year}-01", periods=12, freq="MS")
    for z in result:
        np.testing.assert_array_equal(z.time.values, expected.values)
    return tuple(result)


def observed_initial_state(latents, *, members, seed, device):
    """Use actual cached November/December latents, never re-encode at control CO2.

    cftime retains the real initialization year beyond numpy's 2262 ns limit.
    Only calendar month, not absolute year, is a network input.
    """
    a, o = latents
    xr.testing.assert_equal(a.time, o.time)
    if list(a.time.dt.month.values[-2:]) != [11, 12]:
        raise ValueError("Controls must share a November/December initialization")
    history = [
        torch.from_numpy(z.isel(time=slice(-2, None)).values[::-1].copy())
        .unsqueeze(0)
        .repeat(members, 1, 1, 1)
        for z in latents
    ]
    dates = pd.DatetimeIndex(a.time.values[-2:][::-1])
    times = [cftime.DatetimeProlepticGregorian(d.year, d.month, 1) for d in dates]
    with fixed_rng(seed, device):
        rng = rng_state(device)
    return dict(history=history, noise=[None, None], times=times, step=0, rng=rng)


def resume_control(model, folder, initial, *, co2, members, seed):
    """One atomic yearly file contains readouts, exact latents and restart state."""
    blocks = sorted(Path(folder).glob("year-*.pt"))
    if [p.name for p in blocks] != [
        f"year-{i:04d}.pt" for i in range(1, len(blocks) + 1)
    ]:
        raise ValueError("Control archive has a missing year")
    state = initial if not blocks else load_checkpoint(blocks[-1])["restart"]
    if state["step"] != 12 * len(blocks):
        raise ValueError("Control restart and saved elapsed time disagree")
    return Forecast(model, None, None, co2=co2, members=members, seed=seed, state=state)


def physical_readout(fields):
    """Keep raw global means and SST boxes; no anomalization during inference."""
    means = xr.Dataset(
        {
            "global_" + name: weighted_mean(x.astype("float64"))
            for name, x in fields.data_vars.items()
            if {"lat", "lon"} <= set(x.dims)
        }
    )
    if "sst" in fields:
        for name, (lat, lon) in BOXES.items():
            means[name] = regional_mean(
                fields.sst.astype("float64"), lat_bounds=lat, lon_bounds=lon
            )
    return means


def forced_change_parts(early_early, early_late, late_early, late_late):
    """Two-factor decoder attribution, averaging both orders of intervention.

    Inputs may be arrays or datasets. The two symmetric contributions sum to
    total; interaction is reported separately, not added again. The latent part
    includes everything the encoder placed there, including its CO2 response.
    """
    return {
        "total": late_late - early_early,
        "latent": 0.5 * ((late_early - early_early) + (late_late - early_late)),
        "decoder_co2": 0.5 * ((early_late - early_early) + (late_late - late_early)),
        "interaction": late_late - late_early - early_late + early_early,
        "latent_at_early_co2": late_early - early_early,
        "latent_at_late_co2": late_late - early_late,
        "co2_at_early_latent": early_late - early_early,
        "co2_at_late_latent": late_late - late_early,
    }


def elapsed_calendar(data):
    """Common synthetic plotting dates; preserve months and expose elapsed years.

    This is only for statistics/plots, after generation on the actual calendar.
    Ensemble subtraction is within a control, never across initialization years.
    """
    expected = np.tile(np.arange(1, 13), data.sizes["time"] // 12)
    np.testing.assert_array_equal(data.time.dt.month, expected)
    serial = data.time.dt.year.values * 12 + data.time.dt.month.values
    if np.any(np.diff(serial) != 1):
        raise ValueError(
            "Controls must retain consecutive actual months before rebasing"
        )
    return data.assign_coords(
        time=pd.date_range("1851-01", periods=len(expected), freq="MS")
    )


def latent_statistics(a, o):
    """Latent drift, ensemble spread and temporal variance in saved coordinates."""
    out = {}
    for component, z in (("atmosphere", a), ("ocean", o)):
        mean = z.mean("member")
        residual = (z - mean) * np.sqrt(z.sizes["member"] / (z.sizes["member"] - 1))
        out[component + "_ensemble_spread"] = z.var("member", ddof=1).mean(
            ("node", "channel")
        )
        out[component + "_ensemble_mean_rms"] = np.sqrt(
            (mean**2).mean(("node", "channel"))
        )
        out[component + "_temporal_variance"] = z.var("time").mean(
            ("member", "node", "channel")
        )
        out[component + "_internal_temporal_variance"] = residual.var("time").mean(
            ("member", "node", "channel")
        )
    return xr.Dataset(out)
