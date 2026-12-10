"""Calendar chronology, conditioning placement and differentiable round trips."""

import numpy as np
import pytest
import torch
import xarray as xr

from monthly_diffusion.diffusion import (
    CoupledLatentDiffusion,
    FrozenDiTBlock,
    calendar_one_hot,
)
from monthly_diffusion.rollout import month_features
from monthly_diffusion.checkpoints import diffusion_parameters
from monthly_diffusion.loading import save_model, load_model
from workflows.training.losses import rollout_loss


def test_calendar_roles_and_year_wrap():
    dates = xr.DataArray(xr.date_range("1999-11", periods=14, freq="MS"), dims="time")
    month = month_features(dates)
    calendar = torch.cat((month[1:-1], month[:-2], month[2:]), -1)
    encoded = calendar_one_hot(calendar).reshape(-1, 3, 12)
    assert encoded.dtype == calendar.dtype
    torch.testing.assert_close(encoded.sum(-1), torch.ones(12, 3))
    expected = (
        np.column_stack(
            (
                dates.dt.month.values[1:-1],
                dates.dt.month.values[:-2],
                dates.dt.month.values[2:],
            )
        )
        - 1
    )
    np.testing.assert_array_equal(encoded.argmax(-1), expected)
    # December history predicts January, not December or February.
    assert encoded[0].argmax(-1).tolist() == [11, 10, 0]
    with pytest.raises(ValueError, match="sin/cos"):
        calendar_one_hot(torch.zeros(2, 2))


def test_factorized_film_preserves_negative_skip_and_has_independent_heads():
    block = FrozenDiTBlock(8, 2, 1.55, calendar_width=16).double()
    with torch.no_grad():
        for layer in (
            block.self_attention.out_proj,
            block.cross_attention.out_proj,
            block.ffn.net[-1],
        ):
            layer.weight.zero_()
            layer.bias.zero_()
        for head in (block.film.month, block.film.noise_level, block.film.co2_shift):
            head.weight.zero_()
            head.bias.zero_()
        block.film.month.bias[:8].fill_(0.25)
        block.film.noise_level.bias[:8].fill_(0.5)
        block.film.month.bias[8:].fill_(2)
        block.film.co2_shift.bias.fill_(-3)
    x = (30 * torch.randn(2, 12, 8, dtype=torch.float64)).requires_grad_()
    conditions = (
        torch.randn(2, 16, dtype=torch.float64),
        torch.randn(2, 8, dtype=torch.float64),
        torch.randn(2, 8, dtype=torch.float64),
    )
    actual = block(x, torch.randn_like(x), conditions)
    torch.testing.assert_close(actual, 1.75 * x - 1, rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 1.75), rtol=0, atol=0)


def test_factorized_size_objective_gradients_and_portable_sampler(tmp_path):
    full = CoupledLatentDiffusion(
        denoiser="factorized_frozen_dit", condition_on_co2=True
    )
    assert sum(p.numel() for p in full.parameters()) == 2_821_744
    small = CoupledLatentDiffusion(
        denoiser="factorized_frozen_dit",
        condition_on_co2=True,
        width=92,
        calendar_width=180,
    )
    assert sum(p.numel() for p in small.parameters()) == 1_398_544
    shallow = CoupledLatentDiffusion(
        denoiser="factorized_frozen_dit",
        condition_on_co2=True,
        width=92,
        calendar_width=180,
        depth=2,
    )
    assert sum(p.numel() for p in shallow.parameters()) == 779_732
    assert diffusion_parameters(shallow) == dict(diffusion_parameters(small), depth=2)
    del shallow
    # The capacity experiment narrows both paths, preserving their budget split.
    fractions = []
    for model in (full, small):
        counts = dict(main=0, month=0, noise=0, co2=0)
        for name, p in model.named_parameters():
            group = (
                "month"
                if ".forcing_mlp." in name or ".film.month." in name
                else (
                    "noise"
                    if ".time_mlp." in name or ".film.noise_level." in name
                    else "co2" if "co2" in name else "main"
                )
            )
            counts[group] += p.numel()
        fractions.append(np.array(list(counts.values())) / sum(counts.values()))
    np.testing.assert_allclose(fractions[0], fractions[1], rtol=0, atol=0.0011)
    del small
    del full
    torch.manual_seed(12)
    model = CoupledLatentDiffusion(
        denoiser="factorized_frozen_dit",
        width=8,
        depth=2,
        n_heads=2,
        n_latent_tokens=12,
        time_embedding_channels=8,
        calendar_width=16,
        condition_on_co2=True,
        co2_transform="log_ratio",
        atmosphere_tau=0.6,
        ocean_tau=2.4,
    )
    dates = xr.DataArray(xr.date_range("1966-11", periods=5, freq="MS"), dims="time")
    months = month_features(dates)[None].expand(2, -1, -1)
    a, o = torch.randn(2, 5, 12, 4), torch.randn(2, 5, 12, 4)
    ppm = torch.tensor(
        [[350.0, 351.0, 352.0, 353.0, 354.0], [360.0, 361.0, 362.0, 363.0, 364.0]]
    )
    loss = rollout_loss(model, a, o, months, co2=ppm, match_rollout_noise=True)
    loss.total.backward()
    assert torch.isfinite(loss.total)
    for head in (model.atmosphere, model.ocean):
        for name, p in head.named_parameters():
            if any(k in name for k in ("forcing_mlp", "time_mlp", "co2_mlp", ".film.")):
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
                assert p.grad.abs().sum() > 0, name
    model.eval()
    calendar = torch.cat((months[:, 1], months[:, 0], months[:, 2]), -1)
    ah, oh = torch.cat((a[:, 1], a[:, 0]), -1), torch.cat((o[:, 1], o[:, 0]), -1)
    noise = (torch.randn_like(a[:, 0]), torch.randn_like(o[:, 0]))
    with torch.no_grad():
        expected = model.sample(calendar, ah, oh, noise=noise, co2=ppm[:, 2])
    path = tmp_path / "factorized.pt"
    save_model(model, path)
    restored = load_model(path, device="cpu")
    assert diffusion_parameters(restored) == diffusion_parameters(model)
    with torch.no_grad():
        actual = restored.sample(calendar, ah, oh, noise=noise, co2=ppm[:, 2])
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    head = restored.atmosphere
    context = torch.randn(2, 12, 20)
    with torch.no_grad():
        first = head(a[:, 0], calendar, context, torch.tensor([20, 700]), co2=ppm[:, 2])
        later = head(
            a[:, 0],
            torch.roll(calendar, 2, -1),
            context,
            torch.tensor([20, 700]),
            co2=ppm[:, 2],
        )
        doubled = head(
            a[:, 0], calendar, context, torch.tensor([20, 700]), co2=2 * ppm[:, 2]
        )
        null = head(a[:, 0], calendar, context, torch.tensor([20, 700]), co2=None)
        dropped = head(
            a[:, 0],
            calendar,
            context,
            torch.tensor([20, 700]),
            co2=ppm[:, 2],
            co2_keep=torch.zeros(2, dtype=torch.bool),
        )
    assert not torch.equal(first, later)
    assert not torch.equal(first, doubled)
    torch.testing.assert_close(null, dropped, rtol=0, atol=0)


@pytest.mark.parametrize(
    "denoiser,options",
    [
        ("factorized_frozen_dit", {}),
        ("factorized_mesh_refiner", {}),
        ("low_rank_mlp", {}),
        ("low_rank_mlp", dict(noise_width=5, co2_width=3)),
    ],
)
def test_combined_model_export_keeps_factorized_architecture(
    tiny_data, tmp_path, train_small_run, denoiser, options
):
    model = train_small_run(tiny_data, tmp_path / "ae_run")
    previous = model.transition
    model.transition = CoupledLatentDiffusion(
        denoiser=denoiser,
        **options,
        condition_on_co2=True,
        width=8,
        depth=2 if denoiser == "low_rank_mlp" and not options else 1,
        n_heads=2,
        calendar_width=16,
        n_latent_tokens=previous.n_latent_tokens,
        atmosphere_latent_channels=previous.atmosphere_latent_channels,
        ocean_latent_channels=previous.ocean_latent_channels,
        co2_transform="log_ratio",
    ).eval()
    # Do not manually repair architecture metadata; export must detect it.
    options = dict(co2=350.0, gaussian_start="1966-01", months=2, members=1, seed=123)
    expected = model.rollout(**options)
    path = tmp_path / "combined_factorized.pt"
    save_model(model, path)
    restored = load_model(path, device="cpu")
    assert restored.transition.denoiser == denoiser
    assert restored.transition.atmosphere.network.calendar_width == 16
    xr.testing.assert_identical(restored.rollout(**options), expected)


def test_wide_two_block_budget_and_conditioning_proportions():
    models = [
        CoupledLatentDiffusion(
            denoiser="factorized_frozen_dit",
            condition_on_co2=True,
            width=92,
            calendar_width=180,
            depth=2,
            n_heads=4,
        ),
        CoupledLatentDiffusion(
            denoiser="factorized_frozen_dit",
            condition_on_co2=True,
            width=240,
            calendar_width=472,
            depth=2,
            n_heads=8,
        ),
    ]
    fractions = []
    for model in models:
        counts = dict(main=0, month=0, noise=0, co2=0)
        for name, p in model.named_parameters():
            group = (
                "month"
                if ".forcing_mlp." in name or ".film.month." in name
                else (
                    "noise"
                    if ".time_mlp." in name or ".film.noise_level." in name
                    else "co2" if "co2" in name else "main"
                )
            )
            counts[group] += p.numel()
        fractions.append(np.array(list(counts.values())) / sum(counts.values()))
    assert sum(p.numel() for p in models[1].parameters()) == 5_016_056
    np.testing.assert_allclose(fractions[0], fractions[1], atol=0.006, rtol=0)
    for head in (models[1].atmosphere, models[1].ocean):
        assert len(head.network.blocks) == 2
        for block in head.network.blocks:
            assert (
                block.self_attention.num_heads == block.cross_attention.num_heads == 8
            )
            assert block.self_attention.head_dim == 30
            assert block.film.month.in_features == 472
            assert (
                block.film.noise_level.in_features
                == block.film.co2_shift.in_features
                == 240
            )
    # Head count repartitions projections without increasing their parameter count.
    four_heads = CoupledLatentDiffusion(
        denoiser="factorized_frozen_dit",
        condition_on_co2=True,
        width=240,
        calendar_width=472,
        depth=2,
        n_heads=4,
    )
    assert sum(p.numel() for p in four_heads.parameters()) == 5_016_056
