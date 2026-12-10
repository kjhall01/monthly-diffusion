"""Physical metrics and portable models, exercised through the editable scripts."""

import csv
import shutil

import numpy as np
import pytest
import torch
import xarray as xr

from monthly_diffusion import Autoencoder, Preprocessor, Variable, load_autoencoder
from monthly_diffusion.checkpoints import load_latents
from monthly_diffusion.preprocessing import select_variables
from monthly_diffusion.rollout import co2_values
from workflows.data.dataloader import ComponentStates
from workflows.data.sources import open_state_dataset
from workflows.run_files import save_history
from workflows.training.losses import reconstruction_mse


def test_reconstruction_normalizes_latitude_weights_for_each_variables_mask():
    # The second variable has only one observed cell. Its contribution must not
    # shrink with its support area, and masked predictions must not affect loss.
    target = torch.tensor(
        [
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[float("nan"), float("nan")], [0.0, float("nan")]],
            ]
        ]
    )
    prediction = torch.tensor(
        [[[[1.0, 1.0], [3.0, 3.0]], [[100.0, 100.0], [3.0, 100.0]]]], requires_grad=True
    )
    per_variable = reconstruction_mse(prediction, target, torch.tensor([0.0, 60.0]))
    torch.testing.assert_close(per_variable, torch.tensor([11 / 3, 9.0]))
    loss = per_variable.mean()
    assert float(loss.detach()) == pytest.approx(19 / 3)
    loss.backward()
    expected_gradient = torch.tensor(
        [[[[1 / 3, 1 / 3], [0.5, 0.5]], [[0.0, 0.0], [3.0, 0.0]]]]
    )
    torch.testing.assert_close(prediction.grad, expected_gradient)


@pytest.mark.parametrize("centering", ["annual_zonal", "gridpoint"])
def test_tensor_inverse_and_original_physical_targets(tiny_data, tmp_path, centering):
    _, ocean, statics, co2, _ = tiny_data
    fields = xr.Dataset(
        {
            "sst": ocean.sst,
            "sic": (ocean.sst / 25).clip(0, 1),
            "mld": ocean.sst * 2,
        }
    )
    fields.sic.values[:, :, 1] = 0
    fields.sic.values[:, :, 2] = 1
    fields.mld.values[:, :, 1] = 0
    variables = select_variables(["sst", "sic", "mld"], "ocean")
    preprocessor = Preprocessor(variables, centering=centering, ocean_support="sst")
    preprocessor.fit_component(fields, "ocean", statics, co2_values(co2, fields.time))
    encoded = preprocessor.encode(fields, "ocean")
    values = torch.tensor(np.stack([encoded[v.name].values for v in variables], axis=1))
    decoded = preprocessor.decode_tensor(values, "ocean")
    expected = preprocessor.decode(encoded, "ocean")
    np.testing.assert_allclose(
        decoded.numpy(),
        np.stack([expected[v.name].values for v in variables], axis=1),
        atol=1e-5,
        rtol=1e-5,
        equal_nan=True,
    )
    state, physical, _, _ = ComponentStates(fields, "ocean", preprocessor, co2)[0]
    assert physical[1, 0, 1] == 0 and physical[1, 0, 2] == 1
    assert physical[2, 0, 1] == 0
    # Even a perfect normalized prediction differs from the clipped raw endpoints.
    mse = reconstruction_mse(
        preprocessor.decode_tensor(state[None], "ocean"),
        physical[None],
        torch.tensor(statics.lat.values),
    )
    assert mse[1] > 0 and mse[2] > 0
    preprocessor.save(tmp_path / "preprocessing.pt")
    restored = Preprocessor.load(tmp_path / "preprocessing.pt")
    torch.testing.assert_close(
        restored.decode_tensor(values, "ocean"), decoded, equal_nan=True
    )


def test_subset_reader_and_custom_variables(tmp_path):
    dataset = xr.Dataset({"custom": ("time", [1, 2])}, coords={"time": [0, 1]})
    path = tmp_path / "custom.nc"
    dataset.to_netcdf(path)
    with open_state_dataset(path) as actual:
        xr.testing.assert_equal(actual, dataset)
    custom = Variable("custom", "atmosphere", "K", weight=0.2)
    assert select_variables(["t2m", custom], "atmosphere") == [
        select_variables(["t2m"], "atmosphere")[0],
        custom,
    ]
    with pytest.raises(ValueError, match="duplicate"):
        select_variables(["t2m", "t2m"], "atmosphere")


def test_old_history_accepts_new_metric_columns(tmp_path):
    history = [
        {"epoch": 1, "train_loss": 0.5},
        {"epoch": 2, "train_loss": 0.4, "train_rmse_t2m": 1.2},
    ]
    save_history(history, tmp_path / "history.csv")
    with (tmp_path / "history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["train_rmse_t2m"] == ""
    assert float(rows[1]["train_rmse_t2m"]) == 1.2
