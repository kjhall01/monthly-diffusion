import numpy as np
import pytest
import torch
import xarray as xr
from workflows.legacy_records import ModelSettings
from monthly_diffusion.preprocessing import Variable

torch.set_num_threads(1)


@pytest.fixture
def tiny_data():
    lat = np.arange(-85, 90, 10.0)
    lon = np.arange(5, 360, 10.0)
    time = xr.date_range("1966-01-01", periods=24, freq="MS")
    coords = dict(time=time, lat=lat, lon=lon)
    rng = np.random.default_rng(4)
    shape = (24, len(lat), len(lon))
    a = xr.Dataset(
        {
            "t2m": (
                ("time", "lat", "lon"),
                (280 + rng.normal(size=shape)).astype("float32"),
            )
        },
        coords=coords,
    )
    o = xr.Dataset(
        {
            "sst": (
                ("time", "lat", "lon"),
                (20 + rng.normal(size=shape)).astype("float32"),
            )
        },
        coords=coords,
    )
    a.t2m.attrs["units"] = "K"
    o.sst.attrs["units"] = "degrees C"
    o.sst.values[:, :, 0] = np.nan
    static = xr.Dataset(
        {
            "phi_s": (("lat", "lon"), rng.normal(size=shape[1:]).astype("float32")),
            "lsm": (("lat", "lon"), np.zeros(shape[1:], dtype="float32")),
        },
        coords=dict(lat=lat, lon=lon),
    )
    co2time = xr.date_range("1966-01-01", periods=50, freq="MS")
    co2 = xr.DataArray(np.linspace(320, 350, 50), dims="time", coords={"time": co2time})
    config = ModelSettings(
        variables=[
            Variable("t2m", "atmosphere", "K", weight=0.5),
            Variable("sst", "ocean", "degrees C", weight=0.5),
        ],
        ae_width=8,
        mesh_levels=(1, 0),
        refiners=(1, 1),
        transition_width=8,
        transition_depth=1,
        transition_heads=2,
        time_embedding_channels=8,
    )
    return a, o, static, co2, config


@pytest.fixture
def run_script():
    """Run an actual script after editing only its top-level parameter assignments.

    Tests do this in memory; users edit the same assignments in their checkout.
    There is no test-only configuration hook in the production scripts.
    """
    import ast
    from pathlib import Path

    def execute(name, **values):
        path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
        tree = ast.parse(path.read_text())
        used = set()
        body = []
        for statement in tree.body:
            names = []
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        names.append(target.id)
                    elif isinstance(target, (ast.Tuple, ast.List)):
                        names += [
                            item.id
                            for item in target.elts
                            if isinstance(item, ast.Name)
                        ]
            if len(names) == 1 and names[0] in values:
                statement.value = ast.Subscript(
                    value=ast.Name(id="test_values", ctx=ast.Load()),
                    slice=ast.Constant(names[0]),
                    ctx=ast.Load(),
                )
                used.add(names[0])
            body.append(statement)
            if len(names) > 1:
                for name in names:
                    if name in values:
                        body += ast.parse(f"{name} = test_values[{name!r}]").body
                        used.add(name)
        assert used == set(values), f"Unknown editable parameters: {set(values) - used}"
        tree.body = body
        ast.fix_missing_locations(tree)
        namespace = dict(__name__="__main__", __file__=str(path), test_values=values)
        import sys

        previous = sys.argv
        try:
            sys.argv = [str(path)]
            exec(compile(tree, str(path), "exec"), namespace)
        finally:
            sys.argv = previous
        return namespace

    return execute


@pytest.fixture
def train_small_run(run_script):
    from monthly_diffusion.loading import load_models
    from monthly_diffusion.checkpoints import file_digest
    import json

    def train(data, directory, *, device="cpu", condition_on_co2=True):
        a, o, statics, co2, config = data
        directory.parent.mkdir(parents=True, exist_ok=True)
        physical = directory.parent / "state.nc"
        forcing = directory.parent / "co2.nc"
        xr.merge([a, o, statics]).to_netcdf(physical)
        co2.rename("co2").to_dataset().to_netcdf(forcing)
        run_script(
            "train_autoencoders",
            RUN_DIR=directory,
            DATA=physical,
            CO2=forcing,
            TRAIN_PERIOD=slice("1966-01", "1966-12"),
            VALIDATION_PERIOD=slice("1967-01", "1967-12"),
            ATMOSPHERE_VARIABLES=["t2m"],
            OCEAN_VARIABLES=["sst"],
            WIDTH=8,
            MESH_LEVELS=(1, 0),
            REFINERS=(1, 1),
            EPOCHS=1,
            DEVICE=device,
            THREADS=1,
        )
        calibration = dict(
            source_run=str(directory),
            treatment="monthly_and_trend_removed",
            components={},
        )
        for component, tau in (("atmosphere", 0.5), ("ocean", 2.0)):
            calibration["components"][component] = dict(
                tau_months=tau,
                rho1=float(np.exp(-1 / tau)),
                **{
                    key: file_digest(directory / component / filename)
                    for filename, key in (
                        ("model.pt", "model_digest"),
                        ("setup.pt", "setup_digest"),
                        ("latents.pt", "latent_cache_digest"),
                    )
                },
            )
        path = directory / "analysis/latent_memory/calibration.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(calibration))
        transition = directory / "transition_factorized_2blocks"
        run_script(
            "beta_vae/train_diffusion",
            SOURCE_RUN=directory,
            RUN_DIR=transition,
            AE_WIDTH=8,
            AE_MESH_LEVELS=(1, 0),
            LATENT_NODES=12,
            WIDTH=8,
            CALENDAR_WIDTH=16,
            HEADS=2,
            TIME_EMBEDDING_CHANNELS=8,
            EPOCHS=1,
            DEVICE=device,
            THREADS=1,
        )
        return load_models(transition, device=device)

    return train
