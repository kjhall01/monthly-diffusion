"""An interrupted partial epoch must not publish a completed model."""

import pytest
import torch
from monthly_diffusion.checkpoints import load_checkpoint
from _support import time_limit


def test_autoencoder_interruption_replays_from_consistent_epoch(
    tiny_data, tmp_path, run_script, monkeypatch
):
    import xarray as xr

    a, o, statics, co2, _ = tiny_data
    data, forcing = tmp_path / "data.nc", tmp_path / "co2.nc"
    xr.merge([a, o, statics]).to_netcdf(data)
    co2.rename("co2").to_dataset().to_netcdf(forcing)
    options = dict(
        DATA=data,
        CO2=forcing,
        TRAIN_PERIOD=slice("1966-01", "1966-12"),
        VALIDATION_PERIOD=slice("1967-01", "1967-12"),
        ATMOSPHERE_VARIABLES=["t2m"],
        OCEAN_VARIABLES=["sst"],
        WIDTH=8,
        MESH_LEVELS=(1, 0),
        REFINERS=(1, 1),
        EPOCHS=2,
        DEVICE="cpu",
        THREADS=1,
    )
    interrupted, complete = tmp_path / "interrupted", tmp_path / "complete"
    calls = 0

    def stop_during_second_epoch(deadline):
        nonlocal calls
        checkpoint = interrupted / "atmosphere/latest.pt"
        if checkpoint.exists() and load_checkpoint(checkpoint)["epoch"] >= 1:
            calls += 1
            if calls == 2:  # One extra optimizer update after the committed epoch.
                raise time_limit.TrainingTimeLimit()

    with monkeypatch.context() as patch:
        patch.setattr(time_limit, "check_time_limit", stop_during_second_epoch)
        with pytest.raises(SystemExit) as error:
            run_script("train_autoencoders", RUN_DIR=interrupted, **options)
        assert error.value.code == 75
    assert not (interrupted / "atmosphere/model.pt").exists()
    checkpoint = load_checkpoint(interrupted / "atmosphere/latest.pt")
    assert checkpoint["epoch"] == 1 and checkpoint["step"] == 3
    assert checkpoint["best_snapshot"]["epoch"] == 1
    run_script("train_autoencoders", RUN_DIR=interrupted, **options)
    run_script("train_autoencoders", RUN_DIR=complete, **options)
    for component in ("atmosphere", "ocean"):
        resumed = load_checkpoint(interrupted / component / "latest.pt")
        original = load_checkpoint(complete / component / "latest.pt")
        for key in (
            "model",
            "optimizer",
            "ema",
            "epoch",
            "step",
            "best",
            "patience_best",
            "stale",
        ):
            torch.testing.assert_close(resumed[key], original[key], rtol=0, atol=0)
        torch.testing.assert_close(
            resumed["rng"]["torch"], original["rng"]["torch"], rtol=0, atol=0
        )
        assert resumed["epoch"] == 2
        assert (interrupted / component / "model.pt").exists()


def test_diffusion_interruption_restores_optimizer_ema_and_rng(
    tiny_data, tmp_path, train_small_run, run_script, monkeypatch
):
    train_small_run(tiny_data, tmp_path / "ae")
    options = dict(
        SOURCE_RUN=tmp_path / "ae",
        AE_WIDTH=8,
        AE_MESH_LEVELS=(1, 0),
        LATENT_NODES=12,
        WIDTH=8,
        CALENDAR_WIDTH=16,
        HEADS=2,
        TIME_EMBEDDING_CHANNELS=8,
        EPOCHS=2,
        DEVICE="cpu",
        THREADS=1,
    )
    interrupted, complete = tmp_path / "interrupted", tmp_path / "complete"
    calls = 0

    def stop(deadline):
        nonlocal calls
        checkpoint = interrupted / "diffusion/latest.pt"
        if checkpoint.exists() and load_checkpoint(checkpoint)["epoch"] >= 1:
            calls += 1
            if calls == 3:
                raise time_limit.TrainingTimeLimit()

    with monkeypatch.context() as patch:
        patch.setattr(time_limit, "check_time_limit", stop)
        with pytest.raises(SystemExit) as error:
            run_script("train_diffusion", RUN_DIR=interrupted, **options)
        assert error.value.code == 75
    assert not (interrupted / "diffusion/model.pt").exists()
    assert load_checkpoint(interrupted / "diffusion/latest.pt")["epoch"] == 1
    run_script("train_diffusion", RUN_DIR=interrupted, **options)
    run_script("train_diffusion", RUN_DIR=complete, **options)
    resumed = load_checkpoint(interrupted / "diffusion/latest.pt")
    original = load_checkpoint(complete / "diffusion/latest.pt")
    for key in (
        "model",
        "optimizer",
        "ema",
        "epoch",
        "step",
        "best",
        "patience_best",
        "stale",
    ):
        torch.testing.assert_close(resumed[key], original[key], rtol=0, atol=0)
    torch.testing.assert_close(
        resumed["rng"]["torch"], original["rng"]["torch"], rtol=0, atol=0
    )
