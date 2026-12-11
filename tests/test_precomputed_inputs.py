"""Caching inputs must not change batches, training randomness or selected weights."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
import xarray as xr

from monthly_diffusion.data import ComponentStates
from monthly_diffusion.preprocessing import Preprocessor, select_variables
from monthly_diffusion.rollout import co2_values, rng_state
from monthly_diffusion.checkpoints import load_checkpoint
from _support import arguments, time_limit


def assert_exact(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)


def test_materialized_samples_masks_shuffle_and_rng(tiny_data):
    atmosphere, ocean, statics, co2, _ = tiny_data
    # Exercise identity, inverse-softplus and logit, including ice endpoints,
    # missing land, an all-missing training cell and a changing validation cell.
    fields = xr.Dataset(
        dict(sst=ocean.sst, sic=(ocean.sst / 25).clip(0, 1), mld=ocean.sst * 2)
    )
    fields.sic.values[:, :, 1] = 0
    fields.sic.values[:, :, 2] = 1
    fields.mld.values[:, :, 1] = 0
    fields.sst.values[:36, 1, 1] = np.nan
    training = fields.isel(time=slice(0, 36))
    pp = Preprocessor(select_variables(["sst", "sic", "mld"], "ocean"))
    pp.fit_component(training, "ocean", statics, co2_values(co2, training.time))
    for split in (training, fields.isel(time=slice(36, None))):
        original = ComponentStates(split, "ocean", pp, co2)
        before = rng_state(torch.device("cpu"))
        prepared = original.materialize()
        after = rng_state(torch.device("cpu"))
        assert_exact(before["torch"], after["torch"])
        np.testing.assert_equal(before["numpy"], after["numpy"])
        assert before["python"] == after["python"]
        assert all(
            t.device.type == "cpu" and t.dtype == torch.float32
            for t in prepared.tensors
        )
        for index in range(len(original)):
            assert_exact(original[index], prepared[index])
        # DataLoader iterator construction also consumes a seed. Match that too.
        outputs = []
        for dataset in (original, prepared):
            torch.manual_seed(123)
            loader = DataLoader(
                dataset,
                batch_size=4,
                shuffle=True,
                generator=torch.Generator().manual_seed(456),
            )
            outputs.append((list(loader), torch.get_rng_state()))
        assert_exact(outputs[0], outputs[1])
        state, physical, _, _ = prepared[0]
        assert physical[1, 0, 1] == 0 and physical[1, 0, 2] == 1
        assert physical[2, 0, 1] == 0
    calls = 0

    def interrupt():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise time_limit.TrainingTimeLimit()

    with pytest.raises(time_limit.TrainingTimeLimit):
        original.materialize(check_interruption=interrupt)
    assert calls == 3


def test_complete_training_identical_to_on_demand(
    tiny_data, tmp_path, run_script, monkeypatch
):
    atmosphere, ocean, statics, co2, _ = tiny_data
    data, forcing = tmp_path / "state.nc", tmp_path / "co2.nc"
    xr.merge((atmosphere, ocean, statics)).to_netcdf(data)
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
    old, new = tmp_path / "on_demand", tmp_path / "precomputed"
    parse = arguments.training_arguments

    def streaming(*args, **kwargs):
        parsed = parse(*args, **kwargs)
        parsed.stream = True
        return parsed

    with monkeypatch.context() as patch:
        patch.setattr(arguments, "training_arguments", streaming)
        run_script("train_autoencoders", RUN_DIR=old, **options)
    run_script("train_autoencoders", RUN_DIR=new, **options)
    for component in ("atmosphere", "ocean"):
        a, b = [load_checkpoint(root / component / "latest.pt") for root in (old, new)]
        for key in (
            "model",
            "optimizer",
            "ema",
            "epoch",
            "step",
            "best",
            "patience_best",
            "stale",
            "best_snapshot",
        ):
            assert_exact(a[key], b[key])
        assert_exact(a["rng"]["torch"], b["rng"]["torch"])
        np.testing.assert_equal(a["rng"]["numpy"], b["rng"]["numpy"])
        assert a["rng"]["python"] == b["rng"]["python"]
        for row_a, row_b in zip(a["history"], b["history"]):
            assert {k: v for k, v in row_a.items() if k != "seconds"} == {
                k: v for k, v in row_b.items() if k != "seconds"
            }
        a, b = [load_checkpoint(root / component / "model.pt") for root in (old, new)]
        assert (a["epoch"], a["score"]) == (b["epoch"], b["score"])
        assert_exact(a["model"], b["model"])
        a, b = [load_checkpoint(root / component / "latents.pt") for root in (old, new)]
        for split in ("training", "validation"):
            assert_exact(a[split], b[split])
        assert_exact(a["normalizer"].mean, b["normalizer"].mean)
        assert_exact(a["normalizer"].std, b["normalizer"].std)
