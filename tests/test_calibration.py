import json
import runpy
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import xarray as xr
from monthly_diffusion.calibration import calibrate_noise, load_noise_calibration
from monthly_diffusion.checkpoints import atomic_save, file_digest
from monthly_diffusion.preprocessing import LatentNormalizer


def test_calibration_driver_ties_fits_to_artifacts_and_dates(tmp_path, monkeypatch):
    from pathlib import Path

    dates = xr.DataArray(xr.date_range("1966-01", periods=60, freq="MS"), dims="time")
    rng = np.random.default_rng(21)
    run = tmp_path / "ae"
    run.mkdir()
    (run / "run.json").write_text(
        json.dumps(
            dict(
                format_version=2,
                source=dict(state_zarr="unused.nc", co2_netcdf="unused.nc"),
                training_period=["1966-01", "1969-12"],
                validation_period=["1970-01", "1970-12"],
            )
        )
    )
    expected = []
    for component, rho in (("atmosphere", 0.4), ("ocean", 0.8)):
        z = rng.normal(size=(60, 12, 4))
        for i in range(1, len(z)):
            z[i] = rho * z[i - 1] + np.sqrt(1 - rho * rho) * z[i]
        z = torch.tensor(z, dtype=torch.float32)
        scaler = LatentNormalizer().fit(z[:48])
        training = scaler.normalize(z[:48])
        directory = run / component
        directory.mkdir()
        atomic_save(dict(parameters=dict(latent_channels=4)), directory / "model.pt")
        atomic_save(
            dict(
                preprocessor=SimpleNamespace(training_times=dates.values[:48]),
                validation_times=dates.values[48:],
            ),
            directory / "setup.pt",
        )
        atomic_save(
            dict(
                training=training,
                validation=scaler.normalize(z[48:]),
                normalizer=scaler,
                training_time=dates[:48],
                validation_time=dates[48:],
                model_digest=file_digest(directory / "model.pt"),
                setup_digest=file_digest(directory / "setup.pt"),
            ),
            directory / "latents.pt",
        )
        expected.append(
            calibrate_noise(training.numpy(), dates[:48].dt.month.values)[1]
        )
    script = Path(__file__).resolve().parents[1] / "scripts/calibrate_noise.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--run", str(run)])
    runpy.run_path(str(script), run_name="__main__")
    np.testing.assert_array_equal(load_noise_calibration(run), expected)
    assert (run / "ocean/normalizer.pt").exists()
    # Contents, not absolute source directory, identify a portable calibration.
    moved = tmp_path / "moved"
    run.rename(moved)
    np.testing.assert_array_equal(load_noise_calibration(moved), expected)
    path = moved / "run.json"
    original = path.read_text()
    record = json.loads(original)
    record["training_period"] = ["1967-01", "1969-12"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Training period changed"):
        load_noise_calibration(moved)
    path.write_text(original)
    with (moved / "ocean/latents.pt").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed after noise calibration"):
        load_noise_calibration(moved)
