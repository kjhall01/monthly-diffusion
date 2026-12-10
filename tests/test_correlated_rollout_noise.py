"""Loss corruption and generated histories share the same fresh AR(1) chain."""

import math
import pytest
import torch

from monthly_diffusion.diffusion import CoupledLatentDiffusion
from workflows.training.losses import rollout_loss, loss_terms


@pytest.mark.parametrize("coupling", ["jacobi", "atmosphere_first"])
@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("condition_on_co2", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_shared_noise_reaches_corruption_v_targets_and_sampler(
    monkeypatch, coupling, steps, condition_on_co2, weighted
):
    torch.manual_seed(8)
    model = CoupledLatentDiffusion(
        denoiser="frozen_dit",
        n_latent_tokens=4,
        width=8,
        depth=1,
        n_heads=2,
        time_embedding_channels=8,
        coupling=coupling,
        atmosphere_tau=0.5,
        ocean_tau=6.0,
        condition_on_co2=condition_on_co2,
        co2_transform="log_ratio",
    )
    a, o = torch.randn(2, steps + 2, 4, 4), torch.randn(2, steps + 2, 4, 4)
    months = torch.randn(2, steps + 2, 2)
    co2 = torch.arange(steps + 2).expand(2, -1) + 300.0
    innovations, terminals = [], []
    corrupted = {c: [] for c in ("atmosphere", "ocean")}
    sampled = {c: [] for c in corrupted}
    generated = []
    co2_calls = []
    original_random, original_terminal = torch.randn_like, model.terminal_noise

    def draw(like, *args, **kwargs):
        result = original_random(like, *args, **kwargs)
        innovations.append(result.clone())
        return result

    def terminal(ah, oh, previous):
        expected = (None, None) if not terminals else terminals[-1]
        for actual, value in zip(previous, expected):
            if value is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, value, rtol=0, atol=0)
        result = original_terminal(ah, oh, previous)
        terminals.append(result)
        return result

    monkeypatch.setattr(torch, "randn_like", draw)
    monkeypatch.setattr(model, "terminal_noise", terminal)
    for component in corrupted:
        head = getattr(model, component)
        if condition_on_co2:

            def check_co2(_, args, kwargs):
                # Every loss and every sampler evaluation sees the target month,
                # including evaluations after feeding a generated history back.
                expected = co2[:, len(terminals) + 1]
                torch.testing.assert_close(kwargs["co2"], expected, rtol=0, atol=0)
                co2_calls.append(kwargs["co2"].clone())

            head.register_forward_pre_hook(check_co2, with_kwargs=True)
        original_diffuse, original_denoise = head.diffuse, head.denoise

        def diffuse(
            z,
            t=None,
            noise=None,
            component=component,
            head=head,
            original=original_diffuse,
        ):
            assert noise is not None
            noisy, target, timestep = original(z, t, noise)
            alpha, sigma = head.schedule(timestep, z)
            torch.testing.assert_close(noisy, alpha * z + sigma * noise, rtol=0, atol=0)
            torch.testing.assert_close(
                target, alpha * noise - sigma * z, rtol=0, atol=0
            )
            corrupted[component].append(noise)
            return noisy, target, timestep

        def denoise(
            calendar,
            history,
            noise,
            *args,
            component=component,
            original=original_denoise,
            **kwargs,
        ):
            sampled[component].append(noise)
            result = original(calendar, history, noise, *args, **kwargs)
            result.retain_grad()
            generated.append(result)
            return result

        monkeypatch.setattr(head, "diffuse", diffuse)
        monkeypatch.setattr(head, "denoise", denoise)
    if coupling == "jacobi":
        original = model.denoise

        def denoise(*args, **kwargs):
            assert kwargs["noise"] is not None
            for component, noise in zip(corrupted, kwargs["noise"]):
                sampled[component].append(noise)
            result = original(*args, **kwargs)
            for z in result[:2]:
                z.retain_grad()
                generated.append(z)
            return result

        monkeypatch.setattr(model, "denoise", denoise)

    loss = rollout_loss(
        model,
        a,
        o,
        months,
        co2=co2 if condition_on_co2 else None,
        match_rollout_noise=True,
        step_weights=(1.0, 0.25, 0.1)[:steps] if weighted else None,
    )
    if condition_on_co2:
        assert len(co2_calls) >= 2 * steps
    assert len(terminals) == steps  # includes the final, loss-only forecast month
    assert len(innovations) == 2 * steps  # no second independent corruption draw
    for i, (noise_a, noise_o) in enumerate(terminals):
        for c, noise, tau, offset in (
            ("atmosphere", noise_a, 0.5, 0),
            ("ocean", noise_o, 6.0, 1),
        ):
            assert corrupted[c][i] is noise
            if i < steps - 1 or (coupling == "atmosphere_first" and c == "atmosphere"):
                assert sampled[c][i] is noise
            expected = innovations[2 * i + offset]
            if i:
                rho = math.exp(-1 / tau)
                expected = (
                    rho * terminals[i - 1][offset] + math.sqrt(1 - rho * rho) * expected
                )
            torch.testing.assert_close(noise, expected, rtol=0, atol=0)
    # Later losses must still train earlier sampled histories through the solver.
    (loss.atmosphere[-1] + loss.ocean[-1]).backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    if steps > 1:
        assert generated[0].grad is not None and generated[0].grad.abs().sum() > 0


def test_default_retains_original_values_gradients_and_rng_order():
    torch.manual_seed(82)
    model = CoupledLatentDiffusion(
        n_latent_tokens=4, width=8, depth=1, n_heads=2, time_embedding_channels=8
    )
    a, o, months = (
        torch.randn(2, 5, 4, 4),
        torch.randn(2, 5, 4, 4),
        torch.randn(2, 5, 2),
    )
    torch.manual_seed(98)
    ap, ac, op, oc = a[:, 0], a[:, 1], o[:, 0], o[:, 1]
    previous, terms = (None, None), []
    for step in range(3):
        ah, oh = torch.cat((ac, ap), -1), torch.cat((oc, op), -1)
        calendar = torch.cat(
            (months[:, step + 1], months[:, step], months[:, step + 2]), -1
        )
        terms.append(
            loss_terms(model, a[:, step + 2], o[:, step + 2], calendar, ah, oh)[
                "transition"
            ]
        )
        if step < 2:
            generated_a, generated_o, na, no = model.denoise(
                calendar, ah, oh, previous_noise=previous
            )
            ap, ac, op, oc, previous = ac, generated_a, oc, generated_o, (na, no)
    expected = torch.stack(terms).mean()
    expected_rng = torch.get_rng_state()
    expected.backward()
    gradients = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    model.zero_grad(set_to_none=True)
    torch.manual_seed(98)
    actual = rollout_loss(model, a, o, months).transition
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    actual.backward()
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)


def test_correlated_training_draws_change_but_fixed_validation_rng_repeats():
    torch.manual_seed(83)
    model = CoupledLatentDiffusion(
        n_latent_tokens=4, width=8, depth=1, n_heads=2, time_embedding_channels=8
    )
    a, o, months = (
        torch.randn(2, 5, 4, 4),
        torch.randn(2, 5, 4, 4),
        torch.randn(2, 5, 2),
    )
    torch.manual_seed(901)
    first = rollout_loss(model, a, o, months, match_rollout_noise=True).transition
    second = rollout_loss(model, a, o, months, match_rollout_noise=True).transition
    assert not torch.equal(first, second)
    torch.manual_seed(901)
    repeated = rollout_loss(model, a, o, months, match_rollout_noise=True).transition
    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
