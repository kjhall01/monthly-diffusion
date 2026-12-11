"""Corruption draws, history gradients and component-detach contracts."""

import math
import torch
from monthly_diffusion import CoupledLatentDiffusion
from monthly_diffusion.losses import rollout_loss


def test_corruption_and_sample_share_independent_ar1_chains(monkeypatch):
    torch.manual_seed(8)
    model = CoupledLatentDiffusion(
        width=8,
        n_heads=2,
        n_latent_tokens=12,
        calendar_width=16,
        time_embedding_channels=8,
        atmosphere_tau=0.52,
        ocean_tau=3.03,
    )
    a, o = torch.randn(2, 5, 12, 4), torch.randn(2, 5, 12, 4)
    months = torch.randn(2, 5, 2)
    co2 = torch.arange(5).expand(2, -1) + 300.0
    draws, terminal, generated = [], [], []
    corrupt = [[], []]
    original_random = torch.randn_like

    def draw(x, *args, **kwargs):
        value = original_random(x, *args, **kwargs)
        draws.append(value)
        return value

    monkeypatch.setattr(torch, "randn_like", draw)
    for i, head in enumerate((model.atmosphere, model.ocean)):
        diffuse = head.diffuse

        def record(z, t=None, noise=None, i=i, diffuse=diffuse):
            corrupt[i].append(noise)
            return diffuse(z, t, noise)

        monkeypatch.setattr(head, "diffuse", record)
    denoise = model.denoise

    def sample(*args, **kwargs):
        terminal.append(kwargs["noise"])
        result = denoise(*args, **kwargs)
        for z in result[:2]:
            z.retain_grad()
            generated.append(z)
        return result

    monkeypatch.setattr(model, "denoise", sample)
    loss = rollout_loss(model, a, o, months, co2=co2)
    assert len(draws) == 6 and len(terminal) == 2
    for component, tau in enumerate((0.52, 3.03)):
        for step in range(3):
            noise = corrupt[component][step]
            expected = draws[2 * step + component]
            if step:
                rho = math.exp(-1 / tau)
                expected = (
                    rho * corrupt[component][step - 1]
                    + math.sqrt(1 - rho * rho) * expected
                )
            torch.testing.assert_close(noise, expected, rtol=0, atol=0)
            if step < 2:
                assert noise is terminal[step][component]
    torch.testing.assert_close(loss.total, loss.transition * 0.01, rtol=0, atol=0)
    (loss.atmosphere[-1] + loss.ocean[-1]).backward()
    assert all(z.grad is not None and z.grad.abs().sum() > 0 for z in generated)
    own = torch.randn(1, 12, 8, requires_grad=True)
    other = torch.randn_like(own, requires_grad=True)
    noisy = torch.randn(1, 12, 4, requires_grad=True)
    model._atmosphere_context(own, other, noisy).sum().backward()
    assert own.grad is not None and other.grad is None and noisy.grad is None
