"""A sampled bottleneck trains; deterministic caches and old checkpoints still work."""

import json

import numpy as np
import pytest
import torch
import xarray as xr

from monthly_diffusion.autoencoder import Autoencoder
from monthly_diffusion.checkpoints import (
    autoencoder_parameters,
    file_digest,
    load_checkpoint,
    load_latents,
)
from monthly_diffusion.loading import load_model, load_models, save_model
from monthly_diffusion.mesh import build_mesh_hierarchy
from monthly_diffusion.rollout import fixed_rng
from workflows.data.dataloader import ComponentStates
from workflows.training.losses import reconstruction_mse, standard_normal_kl


def test_kl_is_mean_per_coordinate_and_has_correct_gradients():
    mean = torch.tensor([0.2, -0.7, 1.3], dtype=torch.double, requires_grad=True)
    log_variance = torch.tensor(
        [-4.0, 0.0, 0.3], dtype=torch.double, requires_grad=True
    )
    posterior = torch.distributions.Normal(mean, (0.5 * log_variance).exp())
    prior = torch.distributions.Normal(torch.zeros_like(mean), torch.ones_like(mean))
    kl = standard_normal_kl(mean, log_variance)
    torch.testing.assert_close(
        kl, torch.distributions.kl_divergence(posterior, prior).mean()
    )
    torch.testing.assert_close(
        standard_normal_kl(mean.repeat(5), log_variance.repeat(5)), kl
    )
    assert standard_normal_kl(torch.zeros(8), torch.zeros(8)) == 0
    kl.backward()
    torch.testing.assert_close(mean.grad, mean.detach() / 3)
    torch.testing.assert_close(
        log_variance.grad, 0.5 * log_variance.detach().expm1() / 3
    )


@pytest.mark.parametrize("mask_aware", [False, True])
def test_variational_bottleneck_gradients_masks_and_portable_roundtrip(
    tmp_path, mask_aware
):
    torch.manual_seed(5)
    geometry = build_mesh_hierarchy(nlat=18, nlon=36, mesh_levels=(1, 0))
    options = dict(
        statics=torch.randn(2, 18, 36),
        width=8,
        latent_channels=4,
        refiners=(1, 1),
        refiner_mlp_ratio=0,
        transfer_bypass=True,
        mask_aware=mask_aware,
        film_month_width=16,
        film_co2_width=16,
    )
    plain = Autoencoder(2, geometry, (18, 36), **options)
    vae = Autoencoder(2, geometry, (18, 36), variational=True, **options)
    missing, unexpected = vae.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and set(missing) == {
        "encoder.log_variance_projection.weight",
        "encoder.log_variance_projection.bias",
    }
    fields = torch.randn(3, 2, 18, 36)
    if mask_aware:
        fields[:, :, :, :12] = torch.nan
    month = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]])
    co2 = torch.tensor([[0.1], [0.4], [0.7]])
    # The extra head does not alter the mean path, even in training mode.
    for expected, actual in zip(plain(fields, month, co2), vae(fields, month, co2)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    mean, log_variance = vae.encode_distribution(fields, month, co2)
    torch.testing.assert_close(log_variance, torch.full_like(mean, -4))
    with fixed_rng(17, torch.device("cpu")):
        sampled, mu, lv = vae.sample_reconstruction(fields, month, co2)
    # Replay reparameterization independently, including ocean support at decode.
    with fixed_rng(17, torch.device("cpu")):
        z = mean + log_variance.mul(0.5).exp() * torch.randn_like(mean)
    mask = torch.isfinite(fields[:, 0]) if mask_aware else None
    torch.testing.assert_close(sampled, vae.decode(z, month, co2, node_mask=mask))
    other, _, _ = vae.sample_reconstruction(fields, month, co2)
    assert not torch.equal(sampled, other)
    sampled_loss = reconstruction_mse(sampled, fields, torch.arange(-85, 90, 10)).mean()
    sampled_loss.backward(retain_graph=True)
    for head in (vae.encoder.latent_projection, vae.encoder.log_variance_projection):
        assert head.weight.grad is not None
        assert (
            torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum() > 0
        )
    vae.zero_grad(set_to_none=True)
    standard_normal_kl(mu, lv).backward()
    assert vae.encoder.latent_projection.weight.grad.abs().sum() > 0
    assert vae.encoder.log_variance_projection.bias.grad.abs().sum() > 0
    save_model(vae.eval(), tmp_path / "vae.pt")
    loaded = load_model(tmp_path / "vae.pt", device="cpu")
    assert autoencoder_parameters(loaded)["variational"] is True
    assert loaded.encoder.film is loaded.decoder.film
    for actual, expected in zip(
        loaded.encode_distribution(fields, month, co2), (mean, log_variance)
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    save_model(plain, tmp_path / "plain.pt")
    old = load_model(tmp_path / "plain.pt", device="cpu")
    assert "variational" not in autoencoder_parameters(old)
    for actual, expected in zip(old(fields, month, co2), plain(fields, month, co2)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_training_resume_mean_cache_and_source_unchanged(
    tiny_data, tmp_path, run_script, monkeypatch
):
    atmosphere, ocean, statics, co2, _ = tiny_data
    ocean = ocean.copy(deep=True)
    ocean["sic"] = ((ocean.sst - 18) / 5).clip(0, 1)
    ocean.sic.attrs["units"] = "dimensionless"
    ocean.sic.values[:, :, 1] = 0
    ocean.sic.values[:, :, 2] = 1
    data, forcing = tmp_path / "state.nc", tmp_path / "co2.nc"
    xr.merge([atmosphere, ocean, statics]).to_netcdf(data)
    co2.rename("co2").to_dataset().to_netcdf(forcing)
    settings = dict(
        DATA=data,
        CO2=forcing,
        TRAIN_PERIOD=slice("1966-01", "1966-12"),
        VALIDATION_PERIOD=slice("1967-01", "1967-12"),
        ATMOSPHERE_VARIABLES=list(atmosphere),
        OCEAN_VARIABLES=list(ocean),
        WIDTH=8,
        MESH_LEVELS=(1, 0),
        REFINERS=(1, 1),
        EPOCHS=1,
        DEVICE="cpu",
        THREADS=1,
    )
    frozen, log, baseline = [tmp_path / name for name in ("frozen", "log", "baseline")]
    run_script("recreating_frozen/train_autoencoders", RUN_DIR=frozen, **settings)
    run_script(
        "ocean_mask_ice/train_sic_only_log_co2",
        BASELINE_RUN=frozen,
        RUN_DIR=log,
        ATMOSPHERE_MASK_POLICY="support",
        **settings,
    )
    run_script(
        "bypass_seasonal/train_autoencoders",
        BASELINE_RUN=log,
        RUN_DIR=baseline,
        FILM_HIDDEN_WIDTH=8,
        **settings,
    )
    originals = {p: file_digest(p) for p in baseline.rglob("*.pt")}
    # Pin the objective under test; the editable experiment default is now 0.01.
    settings.update(BASELINE_RUN=baseline, FILM_HIDDEN_WIDTH=8, EPOCHS=2, BETA=1e-3)
    script = "bypass_seasonal/train_beta_vae"
    interrupted, complete = tmp_path / "interrupted", tmp_path / "complete"
    from workflows.training import files

    save_progress = files.save_training_progress

    def interrupt(*args, **kwargs):
        save_progress(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(files, "save_training_progress", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_script(script, RUN_DIR=interrupted, **settings)
    run_script(script, RUN_DIR=interrupted, **settings)
    run_script(script, RUN_DIR=complete, **settings)
    model = load_models(interrupted, device="cpu", diffusion=False)
    for component, physical in (("atmosphere", atmosphere), ("ocean", ocean)):
        latest = load_checkpoint(interrupted / component / "latest.pt")
        uninterrupted = load_checkpoint(complete / component / "latest.pt")
        for name, value in latest["model"].items():
            torch.testing.assert_close(
                value, uninterrupted["model"][name], rtol=0, atol=0
            )
        initial = load_checkpoint(interrupted / component / "initial_weights.pt")[
            "model"
        ]
        original = load_checkpoint(baseline / component / "initial_weights.pt")["model"]
        for name, value in original.items():
            torch.testing.assert_close(initial[name], value, rtol=0, atol=0)
        for row in latest["history"]:
            assert row["val_loss"] == pytest.approx(
                row["validation_equal_variable_mse"]
                + 1e-3 * row["validation_kl_per_coordinate"],
                rel=1e-6,
            )
            assert row["train_loss"] == pytest.approx(
                row["train_equal_variable_mse"] + 1e-3 * row["train_kl_per_coordinate"],
                rel=1e-6,
            )
            assert np.isfinite(row["validation_mean_reconstruction_mse"])
            assert row["validation_kl_per_coordinate"] > 0
        ae = getattr(model.autoencoder, component)
        portable = load_model(interrupted / component / "autoencoder.pt", device="cpu")
        ds = ComponentStates(
            physical.isel(time=slice(0, 12)), component, ae.preprocessor, co2
        )
        state, _, month, forcing_values = next(
            iter(torch.utils.data.DataLoader(ds, batch_size=12))
        )
        mean, log_variance = ae.encode_distribution(state, month, forcing_values)
        cached = load_latents(interrupted, component)
        torch.testing.assert_close(
            cached["training"],
            ae.latent_normalizer.normalize(mean),
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            portable.encode(state, month, forcing_values), mean, rtol=0, atol=0
        )
        # Posterior variance learned from reconstruction as well as the KL.
        assert not torch.equal(log_variance, torch.full_like(log_variance, -4))
        objective = json.loads((interrupted / component / "objective.json").read_text())
        assert objective["beta"] == 1e-3 and objective["inference"] == "posterior mean"
    assert not (interrupted / "dynamics").exists()
    finished = {p: file_digest(p) for p in interrupted.rglob("*.pt")}
    run_script(script, RUN_DIR=interrupted, **settings)
    assert all(file_digest(p) == digest for p, digest in finished.items())
    with pytest.raises(ValueError):
        run_script(script, RUN_DIR=interrupted, **dict(settings, BETA=1e-2))
    assert all(file_digest(p) == digest for p, digest in originals.items())
