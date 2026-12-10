"""Wider conditioning keeps frozen FiLM semantics and survives model export."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from monthly_diffusion.autoencoder import Autoencoder, FiLM
from monthly_diffusion.checkpoints import autoencoder_parameters
from monthly_diffusion.loading import load_model, save_model
from monthly_diffusion.mesh import build_mesh_hierarchy


def test_default_film_matches_original_initialization_and_arithmetic():
    # Freeze the old constructor here so compatibility includes random-number
    # consumption, parameter ordering and initialized values, not just shapes.
    torch.manual_seed(17)
    old = nn.Module()
    old.norm = nn.LayerNorm(8, elementwise_affine=False)
    old.static = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 16))
    old.month = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 8))
    old.month_affine = nn.Sequential(nn.SiLU(), nn.Linear(8, 16))
    old.co2_shift = nn.Linear(1, 8, bias=False)
    for layer in (old.static[-1], old.month_affine[-1], old.co2_shift):
        nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    old_rng = torch.get_rng_state()
    statics = torch.arange(22, dtype=torch.float32).reshape(1, 11, 2) / 22
    torch.manual_seed(17)
    current = FiLM(8, statics)
    torch.testing.assert_close(torch.get_rng_state(), old_rng, rtol=0, atol=0)
    assert list(current.state_dict()) == list(old.state_dict())
    for name, weight in old.state_dict().items():
        torch.testing.assert_close(current.state_dict()[name], weight, rtol=0, atol=0)
    # Nonzero learned heads are important: both initial functions ignore month.
    with torch.no_grad():
        for parameter in old.parameters():
            parameter.normal_(std=0.2)
    current.load_state_dict(old.state_dict())
    state, month, co2 = torch.randn(3, 11, 8), torch.randn(3, 2), torch.randn(3, 1)
    s_scale, s_shift = old.static(statics.expand(3, -1, -1)).chunk(2, -1)
    m_scale, m_shift = old.month_affine(old.month(month)).chunk(2, -1)
    expected = (
        F.silu(
            old.norm(state) * (1 + s_scale + m_scale[:, None])
            + s_shift
            + m_shift[:, None]
        )
        + old.co2_shift(co2)[:, None]
    )
    torch.testing.assert_close(current(state, month, co2), expected, rtol=0, atol=0)


@pytest.mark.parametrize("masked", [False, True])
def test_wider_film_gradients_co2_semantics_and_portable_reload(tmp_path, masked):
    geometry = build_mesh_hierarchy(nlat=18, nlon=36, mesh_levels=(1, 0))
    model = Autoencoder(
        2,
        geometry,
        (18, 36),
        statics=torch.randn(2, 18, 36),
        width=8,
        film_hidden_width=24,
        latent_channels=4,
        refiners=(1, 1),
        refiner_mlp_ratio=0,
        residual_film_only=False,
        condition_transfers=True,
        mask_aware=masked,
    )
    assert model.encoder.film is model.decoder.film
    assert autoencoder_parameters(model)["film_hidden_width"] == 24
    with torch.no_grad():
        for film in model.encoder.film:
            for parameter in film.parameters():
                parameter.normal_(std=0.1)
    film = model.encoder.film[-1]
    state = torch.randn(2, geometry.meshes[-1].n_nodes, 8)
    month, co2 = torch.randn(2, 2), torch.randn(2, 1)
    # Wider static/month MLPs must not turn CO2 into a nonlinear conditioner.
    shift = film.co2_shift(torch.full_like(co2, 0.3))[:, None].expand_as(state)
    torch.testing.assert_close(
        film(state, month, co2 + 0.3) - film(state, month, co2),
        shift,
        rtol=2e-5,
        atol=2e-7,
    )
    fields = torch.randn(2, 2, 18, 36)
    if masked:
        fields[:, :, :, :8] = float("nan")
    prediction, latent = model(fields, month, co2)
    assert latent.shape == (2, 12, 4) and torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    for film in model.encoder.film:
        for parameter in film.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    path = tmp_path / "autoencoder.pt"
    save_model(model, path)
    restored = load_model(path, device="cpu")
    assert restored.encoder.film is restored.decoder.film
    assert autoencoder_parameters(restored) == autoencoder_parameters(model)
    for actual, expected in zip(restored(fields, month, co2), (prediction, latent)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
