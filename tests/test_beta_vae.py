"""A sampled bottleneck trains; deterministic caches and old checkpoints still work."""

import pytest
import torch

from monthly_diffusion.autoencoder import Autoencoder
from monthly_diffusion.checkpoints import (
    autoencoder_parameters,
)
from monthly_diffusion.loading import load_model, save_model
from monthly_diffusion.mesh import build_mesh_hierarchy
from monthly_diffusion.rollout import fixed_rng
from monthly_diffusion.losses import reconstruction_mse, standard_normal_kl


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
    vae = Autoencoder(2, geometry, (18, 36), variational=True, **options)
    plain = Autoencoder(2, geometry, (18, 36), variational=True, **options)
    plain.load_state_dict(vae.state_dict())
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
    assert autoencoder_parameters(old)["variational"] is True
    for actual, expected in zip(old(fields, month, co2), plain(fields, month, co2)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
