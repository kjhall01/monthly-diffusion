"""Factorized conditioning supports matched residual-only and full-path DiTs."""

import pytest
import torch
from torch.nn import functional as F
from monthly_diffusion.diffusion import (
    CoupledLatentDiffusion,
    FactorizedFiLM,
    FactorizedDiTBlock,
)
from monthly_diffusion.checkpoints import (
    diffusion_parameters,
    check_diffusion_mesh,
    atomic_save,
)
from monthly_diffusion.loading import save_model, load_model
from workflows.training.losses import rollout_loss
from workflows.training.conditioning import match_dit_initialization


def small_model(**options):
    return CoupledLatentDiffusion(
        **dict(
            dict(
                n_latent_tokens=12,
                width=8,
                depth=2,
                n_heads=2,
                condition_on_co2=True,
                co2_conditioning="film",
                co2_transform="log_ratio",
                residual_film_only=True,
                factorized_film=True,
                static_fields=torch.randn(12, 2),
            ),
            **options,
        )
    )


def test_factorization_and_post_activation_linear_co2():
    torch.manual_seed(10)
    film = FactorizedFiLM(8).double()
    # Open the zero-initialized heads to test the actual conditioned operation.
    with torch.no_grad():
        for p in film.parameters():
            p.normal_(std=0.2)
    x = torch.randn(2, 12, 8, dtype=torch.float64)
    statics = torch.randn(12, 2, dtype=torch.float64)
    month, noise = torch.randn(2, 8, dtype=torch.float64), torch.randn(
        2, 8, dtype=torch.float64
    )
    co2 = torch.tensor([[0.2, 1.0], [0.7, 1.0]], dtype=torch.float64)
    terms = film.modulation(statics, month, noise, co2)
    gs, bs = film.static(statics).chunk(2, -1)
    gm, bm = film.calendar(month).chunk(2, -1)
    gt, bt = film.noise_level(noise).chunk(2, -1)
    expected = (
        F.silu(
            x * (1 + gs[None] + gm[:, None] + gt[:, None])
            + bs[None]
            + bm[:, None]
            + bt[:, None]
        )
        + film.co2_shift(co2[:, :1])[:, None]
    )
    torch.testing.assert_close(film(x, terms), expected)
    higher = co2 + torch.tensor([0.3, 0.0], dtype=torch.float64)
    difference = film(x, film.modulation(statics, month, noise, higher)) - film(
        x, terms
    )
    shift = film.co2_shift(torch.full((2, 1), 0.3, dtype=torch.float64))[
        :, None
    ].expand_as(x)
    torch.testing.assert_close(difference, shift)
    # Month/noise factorization is additive in affine coefficients, with no
    # hidden MLP that mixes their embeddings after summation.
    base = film.modulation(statics, month, noise, co2)
    changed_month = film.modulation(statics, month + 1, noise, co2)
    changed_noise = film.modulation(statics, month, noise + 1, co2)
    both = film.modulation(statics, month + 1, noise + 1, co2)
    for i in (0, 1):
        torch.testing.assert_close(
            both[i] - changed_month[i] - changed_noise[i] + base[i],
            torch.zeros_like(base[i]),
            atol=1e-14,
            rtol=0,
        )


def test_zero_update_keeps_raw_amplitudes_and_gradients():
    block = FactorizedDiTBlock(8, 2, 1.55).double()
    with torch.no_grad():
        for layer in (
            block.self_attention.out_proj,
            block.cross_attention.out_proj,
            block.ffn.net[-1],
        ):
            layer.weight.zero_()
            layer.bias.zero_()
    x = (100 + torch.randn(2, 12, 8, dtype=torch.float64) * 30).requires_grad_()
    result = block(
        x,
        torch.randn_like(x),
        torch.randn(2, 8, dtype=torch.float64),
        torch.randn(2, 8, dtype=torch.float64),
        torch.tensor([[0.2, 1.0], [0.7, 1.0]], dtype=torch.float64),
        torch.randn(12, 2, dtype=torch.float64),
    )
    torch.testing.assert_close(result, x, rtol=0, atol=0)
    result.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)
    assert not block.self_norm.elementwise_affine


def test_full_path_conditions_the_skip_and_removes_its_raw_mean():
    block = FactorizedDiTBlock(8, 2, 1.55, residual_film_only=False).double()
    with torch.no_grad():
        for layer in (
            block.self_attention.out_proj,
            block.cross_attention.out_proj,
            block.ffn.net[-1],
        ):
            layer.weight.zero_()
            layer.bias.zero_()
        block.film.co2_shift.weight.fill_(0.2)
    x = torch.randn(2, 12, 8, dtype=torch.float64).requires_grad_()
    context = torch.randn_like(x)
    calendar, noise = torch.randn(2, 8, dtype=torch.float64), torch.randn(
        2, 8, dtype=torch.float64
    )
    statics = torch.randn(12, 2, dtype=torch.float64)
    co2 = torch.tensor([[0.2, 1.0], [0.7, 1.0]], dtype=torch.float64)
    result = block(x, context, calendar, noise, co2, statics)
    shifted = block(x + 100, context, calendar, noise, co2, statics)
    # Even with zero learned updates, the full-path skip is normalized and
    # conditioned. There is no identity route carrying an arbitrary offset.
    torch.testing.assert_close(result, shifted, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(result, x)
    higher = block(
        x, context, calendar, noise, co2 + co2.new_tensor([0.3, 0.0]), statics
    )
    assert not torch.allclose(result, higher)
    gradient = torch.autograd.grad((result * torch.randn_like(result)).sum(), x)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    torch.testing.assert_close(
        gradient.sum(-1), torch.zeros_like(gradient[..., 0]), rtol=0, atol=1e-12
    )


def test_full_path_keeps_weights_matched_and_normalizes_before_output():
    residual = small_model()
    full = small_model(residual_film_only=False)
    full.load_state_dict(residual.state_dict(), strict=True)
    assert sum(p.numel() for p in full.parameters()) == sum(
        p.numel() for p in residual.parameters()
    )
    head = full.atmosphere
    assert not head.output_norm.elementwise_affine
    projected = []
    hook = head.output_proj.register_forward_pre_hook(
        lambda module, args: projected.append(args[0].detach())
    )
    head(
        torch.randn(2, 12, 4),
        torch.randn(2, 6),
        torch.randn(2, 12, head.condition_channels),
        29,
        co2=350,
    )
    hook.remove()
    torch.testing.assert_close(
        projected[0].mean(-1), torch.zeros(2, 12), rtol=0, atol=2e-7
    )
    with pytest.raises(ValueError, match="context_bypass requires"):
        small_model(residual_film_only=False, context_bypass=True)


@pytest.mark.parametrize("residual_film_only", [True, False])
def test_co2_only_enters_conditioner_and_dropout_cfg_keep_calendar_history(
    residual_film_only,
):
    model = small_model(residual_film_only=residual_film_only).eval()
    head = model.atmosphere
    assert head.context_proj.in_features == head.condition_channels
    assert not hasattr(head, "co2_mlp")
    assert isinstance(
        head.output_norm,
        torch.nn.Identity if residual_film_only else torch.nn.LayerNorm,
    )
    x, f, history = (
        torch.randn(2, 12, 4),
        torch.randn(2, 6),
        torch.randn(2, 12, head.condition_channels),
    )
    # Frozen-style zero initialization: conditioning starts inactive but learns.
    torch.testing.assert_close(
        head(x, f, history, 29, co2=280),
        head(x, f, history, 29, co2=800),
        rtol=0,
        atol=0,
    )
    with torch.no_grad():
        for b in head.blocks:
            b.film.co2_shift.weight.normal_(std=0.1)
            b.film.null_co2.fill_(0.3)
            for branch in (b.film.static, b.film.calendar, b.film.noise_level):
                branch[-1].weight.normal_(std=0.1)
    contexts = []
    hook = head.context_proj.register_forward_pre_hook(
        lambda m, args: contexts.append(args[0].clone())
    )
    low = head(x, f, history, 29, co2=280)
    high = head(x, f, history, 29, co2=800)
    torch.testing.assert_close(contexts[0], history, rtol=0, atol=0)
    torch.testing.assert_close(contexts[1], history, rtol=0, atol=0)
    assert not torch.equal(low, high)
    hook.remove()
    null = head(x, f, history, 29, co2=None)
    dropped = head(
        x, f, history, 29, co2=800, co2_keep=torch.zeros(2, dtype=torch.bool)
    )
    torch.testing.assert_close(null, dropped, rtol=0, atol=0)
    assert not torch.equal(null, low)
    assert not torch.equal(null, head(x, f + 1, history, 29, co2=None))
    assert not torch.equal(null, head(x, f, history + 1, 29, co2=None))
    assert not torch.equal(null, head(x, f, history, 674, co2=None))
    guided = head.predict_v(x, f, history, 29, co2=800, guidance_scale=2)
    torch.testing.assert_close(guided, null + 2 * (high - null))
    ppm = torch.tensor([350.0, 650.0], requires_grad=True)
    output = head(x, f, history, 29, co2=ppm, co2_keep=torch.tensor([False, True]))
    output.square().mean().backward()
    assert ppm.grad[0] == 0 and torch.isfinite(ppm.grad).all() and ppm.grad[1].abs() > 0


@pytest.mark.parametrize(
    "residual_film_only,context_bypass", [(True, False), (True, True), (False, False)]
)
def test_attached_history_learning_and_portable_sampling(
    tmp_path, residual_film_only, context_bypass
):
    model = small_model(
        depth=1, context_bypass=context_bypass, residual_film_only=residual_film_only
    )
    a, o = torch.randn(2, 5, 12, 4), torch.randn(2, 5, 12, 4)
    month, co2 = torch.randn(2, 5, 2), torch.full((2, 5), 350.0)
    loss = rollout_loss(model, a, o, month, co2=co2, loss_weight=1.0)
    loss.total.backward()
    for head in (model.atmosphere, model.ocean):
        film = head.blocks[0].film
        for p in (
            film.co2_shift.weight,
            film.static[-1].weight,
            film.calendar[-1].weight,
            film.noise_level[-1].weight,
        ):
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()
    model.eval()
    restored = load_model(save_model(model, tmp_path / "model.pt"), device="cpu")
    assert restored.residual_film_only == residual_film_only
    assert restored.atmosphere.blocks[0].residual_film_only == residual_film_only
    assert diffusion_parameters(restored) == diffusion_parameters(model)
    torch.testing.assert_close(
        restored.atmosphere.static_fields,
        model.atmosphere.static_fields,
        rtol=0,
        atol=0,
    )
    ah, oh = torch.cat((a[:, 1], a[:, 0]), -1), torch.cat((o[:, 1], o[:, 0]), -1)
    f = torch.cat((month[:, 1], month[:, 0], month[:, 2]), -1)
    noise = (torch.randn_like(a[:, 0]), torch.randn_like(o[:, 0]))
    for x, y in zip(
        model.sample(f, ah, oh, noise=noise, co2=350),
        restored.sample(f, ah, oh, noise=noise, co2=350),
    ):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    parameters = diffusion_parameters(model)
    check_diffusion_mesh(parameters, dict(mesh_levels=(2, 0), rotation=(17, 23, 11)))
    with pytest.raises(ValueError, match="mesh"):
        check_diffusion_mesh(parameters, dict(mesh_levels=(2, 0), rotation=(0, 0, 0)))


def test_factorized_bypass_carries_raw_history_without_conditioning_it():
    head = small_model(context_bypass=True).atmosphere.double()
    with torch.no_grad():
        for block in head.blocks:
            for layer in (
                block.self_attention.out_proj,
                block.cross_attention.out_proj,
                block.ffn.net[-1],
            ):
                layer.weight.zero_()
                layer.bias.zero_()
    noisy = torch.randn(2, 12, 4, dtype=torch.float64)
    calendar = torch.randn(2, 6, dtype=torch.float64)
    history = (
        100 + 30 * torch.randn(2, 12, head.condition_channels, dtype=torch.float64)
    ).requires_grad_()
    expected = head.output_proj(
        head.input_proj(noisy) + head.token_identity + head.context_proj(history)
    )
    actual = head(noisy, calendar, history, 500, co2=350)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Disabling residual updates must remove calendar/CO2 effects while leaving
    # the exact linear response to history amplitude and its gradients intact.
    changed = head(noisy, calendar * 5, history * 2, 20, co2=750)
    expected_change = history @ head.context_proj.weight.T @ head.output_proj.weight.T
    torch.testing.assert_close(
        changed - actual, expected_change, rtol=1e-12, atol=1e-12
    )
    weights = torch.randn_like(actual)
    gradient = torch.autograd.grad((actual * weights).sum(), history)[0]
    torch.testing.assert_close(
        gradient,
        weights @ head.output_proj.weight @ head.context_proj.weight,
        rtol=1e-12,
        atol=1e-12,
    )
    assert head.context_proj.in_features == head.condition_channels


def test_match_shared_epoch_zero_weights(tmp_path):
    torch.manual_seed(1)
    baseline = small_model(
        factorized_film=False, static_fields=None, co2_conditioning="input"
    )
    path = tmp_path / "initial.pt"
    atomic_save(
        dict(epoch=0, initialization=dict(seed=1), model=baseline.state_dict()), path
    )
    target = small_model()
    copied = match_dit_initialization(target, path, seed=1)
    before = baseline.state_dict()
    for name in copied:
        expected = before[name]
        if name.endswith("context_proj.weight"):
            expected = expected[:, :-2]
        torch.testing.assert_close(target.state_dict()[name], expected, rtol=0, atol=0)
    assert target.atmosphere.blocks[0].film.co2_shift.weight.count_nonzero() == 0
    with pytest.raises(ValueError, match="epoch-zero"):
        match_dit_initialization(target, path, seed=2)


@pytest.mark.parametrize(
    "options",
    [
        dict(co2_conditioning="input"),
        dict(denoiser="mesh_dit"),
        dict(gated_branch_film=True),
        dict(condition_on_co2=False),
    ],
)
def test_reject_incompatible_conditioning(options):
    with pytest.raises(ValueError, match="Factorized FiLM requires"):
        small_model(**options)


def test_require_valid_static_fields():
    with pytest.raises(ValueError, match="static_fields"):
        small_model(static_fields=None)
    with pytest.raises(ValueError, match="static_fields"):
        small_model(static_fields=torch.full((12, 2), float("nan")))
