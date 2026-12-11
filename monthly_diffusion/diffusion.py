"""Factorized frozen DiT and coupled v-prediction.

Histories are current/previous. Calendar features are current/previous/target.
The two components use Jacobi coupling: each sees the other's noisy target,
with cross-component gradients detached. Sampling lives in sampler.py.
"""

import math
from enum import Enum
import torch
from torch import nn
from .sampler import TIMESTEPS, denoise_paired_with_timesteps


def noise_schedule(steps=1000, beta_start=0.0001, beta_end=0.02):
    """Signal/noise amplitudes for target corruption and the paired sampler."""
    betas = torch.linspace(beta_start, beta_end, steps)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)
    return (torch.sqrt(alpha_bar), torch.sqrt(1.0 - alpha_bar))


class FeedForward(nn.Module):

    def __init__(self, width: int, ratio: float):
        super().__init__()
        hidden = max(1, int(round(width * ratio)))
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def calendar_one_hot(calendar):
    """Six cyclic inputs -> 36 month indicators, current / previous / target.

    January is sin=0, cos=1. Rounding handles floating-point error and modulo
    handles December/January wrapping. Keep the trainer/Forecast role order.
    This conversion introduces no learned weights or device synchronization.
    """
    if calendar.ndim != 2 or calendar.shape[-1] != 6:
        raise ValueError("Expected current/previous/target sin/cos pairs [batch, 6]")
    angles = torch.atan2(calendar[:, 0::2], calendar[:, 1::2])
    months = (angles * (6 / math.pi)).round().long().remainder(12)
    return (
        torch.nn.functional.one_hot(months, num_classes=12)
        .to(calendar.dtype)
        .flatten(1)
    )


class CalendarFiLM(nn.Module):
    """Separate calendar/noise affine heads and a shift-only CO2 head.

    Accepts global vectors [batch, hidden] or node features [batch, node, hidden].
    This is only an affine map; each denoiser chooses where to apply activation.
    """

    def __init__(self, width, calendar_width, *, noise_width=None, co2_width=None):
        super().__init__()
        noise_width = width if noise_width is None else noise_width
        co2_width = width if co2_width is None else co2_width
        self.month = nn.Linear(calendar_width, 2 * width)
        self.noise_level = nn.Linear(noise_width, 2 * width)
        self.co2_shift = nn.Linear(co2_width, width)
        for head in (self.month, self.noise_level, self.co2_shift):
            nn.init.normal_(head.weight, std=0.001)
            nn.init.zeros_(head.bias)

    def forward(self, x, condition):
        month, noise, co2 = condition
        month_scale, month_shift = self.month(month).chunk(2, -1)
        noise_scale, noise_shift = self.noise_level(noise).chunk(2, -1)
        scale = 1 + month_scale + noise_scale
        shift = month_shift + noise_shift + self.co2_shift(co2)
        if x.ndim == 3:
            scale, shift = (scale[:, None], shift[:, None])
        elif x.ndim != 2:
            raise ValueError("FiLM expects global vectors or node features")
        return x * scale + shift


class FrozenDiTBlock(nn.Module):
    """Original MDv1 block: raw attention skips, then one affine FiLM.

    Calendar and diffusion-noise conditioning act once, after cross-attention.
    LayerNorm feeds the learned updates; it does not replace their skip state.
    This is a native implementation, independent of the old frozen package.
    """

    def __init__(self, width, n_heads, ffn_ratio, *, calendar_width=304):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = FeedForward(width, ffn_ratio)
        self.film = CalendarFiLM(width, calendar_width)

    def forward(self, x, context, condition):
        h = self.self_norm(x)
        h, _ = self.self_attention(h, h, h, need_weights=False)
        x = x + h
        q = self.cross_norm(x)
        kv = self.context_norm(context)
        h, _ = self.cross_attention(q, kv, kv, need_weights=False)
        x = x + h
        x = self.film(x, condition)
        return x + self.ffn(self.ffn_norm(x))


class FrozenDiT(nn.Module):
    """The original denoiser, optionally given an extra CO2 FiLM condition.

    Both attention operations are global over mesh tokens. Geography enters
    through learned node embeddings. There is no static FiLM,
    history-to-output bypass, or replacement of the hidden skip by LayerNorm.
    The shared LatentDiffusion class supplies the noise process and sampler.
    """

    def __init__(
        self,
        latent_channels=4,
        n_latent_tokens=162,
        condition_channels=20,
        width=152,
        depth=2,
        n_heads=8,
        ffn_ratio=1.55,
        time_embedding_channels=64,
        calendar_width=304,
    ):
        super().__init__()
        self.time_embedding_channels = time_embedding_channels
        self.calendar_width = calendar_width
        self.input_proj = nn.Linear(latent_channels, width)
        self.context_proj = nn.Linear(condition_channels, width)
        self.token_identity = nn.Parameter(torch.randn(n_latent_tokens, width) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_channels, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.forcing_mlp = nn.Sequential(
            nn.Linear(36, calendar_width),
            nn.SiLU(),
            nn.Linear(calendar_width, calendar_width),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            (
                FrozenDiTBlock(width, n_heads, ffn_ratio, calendar_width=calendar_width)
                for _ in range(depth)
            )
        )
        self.output_norm = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, latent_channels)

    def forward(self, noisy_latent, calendar, history, timestep, co2_condition=None):
        identity = self.token_identity.to(dtype=noisy_latent.dtype)[None]
        x = self.input_proj(noisy_latent) + identity
        context = self.context_proj(history) + identity
        half = (self.time_embedding_channels + 1) // 2
        frequency = torch.arange(
            half, device=noisy_latent.device, dtype=noisy_latent.dtype
        )
        frequency = torch.exp(-math.log(10000.0) * frequency / max(half - 1, 1))
        phase = timestep.to(dtype=noisy_latent.dtype)[:, None] * frequency[None]
        embedding = torch.cat((phase.sin(), phase.cos()), -1)[
            :, : self.time_embedding_channels
        ]
        if co2_condition is None:
            raise ValueError("Factorized frozen DiT requires a CO2 or null embedding")
        condition = (
            self.forcing_mlp(calendar_one_hot(calendar)),
            self.time_mlp(embedding),
            co2_condition,
        )
        if self.calendar_width is None and co2_condition is not None:
            condition = condition + co2_condition
        for block in self.blocks:
            x = block(x, context, condition)
        return self.output_proj(self.output_norm(x))


def ar1_noise(like, previous=None, *, tau_months, innovation=None):
    """Stationary unit-variance AR(1); tau=0 is independent white noise."""
    if tau_months < 0:
        raise ValueError("Noise timescale cannot be negative")
    innovation = torch.randn_like(like) if innovation is None else innovation
    if previous is None:
        return innovation
    alpha = math.exp(-1.0 / tau_months) if tau_months else 0.0
    return alpha * previous + math.sqrt(1 - alpha**2) * innovation


class LatentDiffusion(nn.Module):
    """One component's v predictor; CO2 is target-month log(ppm / 280)."""

    def __init__(
        self,
        *,
        latent_channels=4,
        n_latent_tokens=162,
        condition_channels=20,
        width=152,
        depth=2,
        n_heads=8,
        ffn_ratio=1.55,
        diffusion_steps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        time_embedding_channels=64,
        calendar_width=304,
        co2_mean=0.0,
        co2_std=1.0,
        co2_reference_ppm=280.0,
    ):
        super().__init__()
        self.denoiser = "factorized_frozen_dit"
        self.n_heads = n_heads
        self.sample_normalizer = nn.Identity()
        self.latent_channels, self.n_latent_tokens = (latent_channels, n_latent_tokens)
        self.condition_channels, self.hidden_channels = (condition_channels, width)
        self.n_forcings, self.n_layers = (6, depth)
        self.diffusion_steps = diffusion_steps
        self.time_embedding_channels = time_embedding_channels
        self.condition_on_co2, self.co2_conditioning = (True, "film")
        self.co2_mean, self.co2_std = (float(co2_mean), float(co2_std))
        self.co2_transform, self.co2_reference_ppm = (
            "log_ratio",
            float(co2_reference_ppm),
        )
        self.network = FrozenDiT(
            latent_channels=latent_channels,
            n_latent_tokens=n_latent_tokens,
            condition_channels=condition_channels,
            width=width,
            depth=depth,
            n_heads=n_heads,
            ffn_ratio=ffn_ratio,
            time_embedding_channels=time_embedding_channels,
            calendar_width=calendar_width,
        )
        self.co2_mlp = nn.Sequential(
            nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.null_co2 = nn.Parameter(torch.zeros(width))
        alpha, sigma = noise_schedule(diffusion_steps, beta_start, beta_end)
        self.register_buffer("alpha", alpha, persistent=False)
        self.register_buffer("sigma", sigma, persistent=False)

    def forward(self, z_noisy, f, z_condition, t, *, co2=None, co2_keep=None):
        batch_size = z_noisy.shape[0]
        self.check_latent(z_noisy, self.latent_channels, "noisy latent")
        f = self.prepare_forcings(f, batch_size, z_noisy)
        context = self.prepare_condition(z_condition, batch_size, z_noisy)
        t = self.prepare_timestep(t, batch_size, z_noisy.device)
        return self.network(
            z_noisy, f, context, t, self.co2_embedding(co2, co2_keep, z_noisy)
        )

    def predict_v(
        self,
        noisy,
        calendar,
        history,
        t,
        *,
        co2=None,
        co2_keep=None,
        guidance_scale=1.0,
    ):
        if guidance_scale != 1 or co2 is None:
            raise ValueError(
                "Supply target-month CO2; classifier guidance is not supported"
            )
        return self(noisy, calendar, history, t, co2=co2, co2_keep=co2_keep)

    def transform_co2(self, co2, like):
        """Raw ppm -> saved scalar transform, applied exactly once."""
        batch = like.shape[0]
        ppm = torch.as_tensor(co2, device=like.device, dtype=like.dtype)
        if ppm.ndim == 0:
            ppm = ppm.expand(batch)
        if ppm.shape == (batch,):
            ppm = ppm[:, None]
        if ppm.shape != (batch, 1):
            raise ValueError("CO2 must be a scalar or one ppm value per sample")
        return (
            torch.log(ppm / self.co2_reference_ppm)
            if self.co2_transform == "log_ratio"
            else (ppm - self.co2_mean) / self.co2_std
        )

    def co2_embedding(self, co2, keep, like):
        """FiLM path: transformed ppm through an MLP, or a learned null token."""
        batch = like.shape[0]
        missing = self.null_co2.to(like).expand(batch, -1)
        if co2 is None:
            return missing
        embedded = self.co2_mlp(self.transform_co2(co2, like))
        if keep is None:
            return embedded
        if keep.shape != (batch,) or keep.dtype != torch.bool:
            raise ValueError("CO2 keep mask must be boolean with shape [batch]")
        return torch.where(keep.to(like.device)[:, None], embedded, missing)

    def prepare_forcings(self, f, batch_size, like):
        if self.n_forcings == 0:
            return like.new_empty(batch_size, 0)
        if f is None:
            raise AssertionError("forcing tensor is required")
        if f.ndim == 1:
            f = f.unsqueeze(0).expand(batch_size, -1)
        if f.shape != (batch_size, self.n_forcings):
            raise AssertionError("forcing tensor has incorrect shape")
        return f.to(device=like.device, dtype=like.dtype)

    def prepare_condition(self, z_condition, batch_size, like):
        if self.condition_channels == 0:
            return like.new_zeros(batch_size, self.n_latent_tokens, 0)
        if z_condition is None:
            raise AssertionError("conditioning latent is required")
        self.check_latent(z_condition, self.condition_channels, "conditioning latent")
        if z_condition.shape[0] != batch_size:
            raise AssertionError("conditioning latent has incorrect batch size")
        return z_condition.to(device=like.device, dtype=like.dtype)

    def prepare_timestep(self, t, batch_size, device):
        if t is None:
            return torch.randint(self.diffusion_steps, (batch_size,), device=device)
        t = torch.as_tensor(t, dtype=torch.long, device=device)
        if t.ndim == 0:
            t = t.expand(batch_size)
        if t.shape != (batch_size,):
            raise AssertionError("diffusion timestep has incorrect shape")
        return t

    def schedule(self, t, like):
        alpha = self.alpha.to(device=like.device, dtype=like.dtype)[t].view(
            like.shape[0], 1, 1
        )
        sigma = self.sigma.to(device=like.device, dtype=like.dtype)[t].view(
            like.shape[0], 1, 1
        )
        return (alpha, sigma)

    def check_latent(self, z, channels, name):
        if z.shape[-2:] != (self.n_latent_tokens, channels):
            raise AssertionError(f"{name} has incorrect shape")

    def diffuse(self, z, t=None, noise=None):
        t = self.prepare_timestep(t, z.shape[0], z.device)
        noise = torch.randn_like(z) if noise is None else noise
        alpha, sigma = self.schedule(t, z)
        return (alpha * z + sigma * noise, alpha * noise - sigma * z, t)


class Coupling(str, Enum):
    JACOBI = "jacobi"


class CoupledLatentDiffusion(nn.Module):
    """Two v predictors, independent calibrated AR(1) chains, one paired sampler."""

    def __init__(
        self,
        *,
        atmosphere_latent_channels=4,
        ocean_latent_channels=4,
        n_latent_tokens=162,
        width=152,
        depth=2,
        n_heads=8,
        ffn_ratio=1.55,
        time_embedding_channels=64,
        calendar_width=304,
        atmosphere_tau=0.5,
        ocean_tau=6.0,
        sampler_timesteps=None,
        co2_mean=0.0,
        co2_std=1.0,
        co2_reference_ppm=280.0,
        coupling="jacobi",
        cross_gradients=False,
        denoiser="factorized_frozen_dit",
        condition_on_co2=True,
        co2_dropout=0.0,
        co2_transform="log_ratio",
        co2_conditioning="film",
    ):
        super().__init__()
        if (
            coupling != "jacobi"
            or cross_gradients
            or denoiser != "factorized_frozen_dit"
            or (not condition_on_co2)
            or co2_dropout
            or (co2_transform != "log_ratio")
            or (co2_conditioning != "film")
        ):
            raise ValueError(
                "Only the release factorized, log-CO2, Jacobi model is supported"
            )
        if any(
            (not math.isfinite(tau) or tau < 0 for tau in (atmosphere_tau, ocean_tau))
        ):
            raise ValueError("Noise timescales must be finite and nonnegative")
        self.coupling, self.cross_gradients = (Coupling.JACOBI, False)
        self.denoiser, self.condition_on_co2 = (denoiser, True)
        self.co2_conditioning, self.co2_dropout = ("film", 0.0)
        self.ffn_ratio = ffn_ratio
        self.atmosphere_latent_channels = atmosphere_latent_channels
        self.ocean_latent_channels = ocean_latent_channels
        self.atmosphere_tau, self.ocean_tau = (atmosphere_tau, ocean_tau)
        a, o = (atmosphere_latent_channels, ocean_latent_channels)
        self.atmosphere = LatentDiffusion(
            latent_channels=a,
            condition_channels=2 * a + 3 * o,
            n_latent_tokens=n_latent_tokens,
            width=width,
            depth=depth,
            n_heads=n_heads,
            ffn_ratio=ffn_ratio,
            time_embedding_channels=time_embedding_channels,
            calendar_width=calendar_width,
            co2_mean=co2_mean,
            co2_std=co2_std,
            co2_reference_ppm=co2_reference_ppm,
        )
        self.ocean = LatentDiffusion(
            latent_channels=o,
            condition_channels=2 * o + 3 * a,
            n_latent_tokens=n_latent_tokens,
            width=width,
            depth=depth,
            n_heads=n_heads,
            ffn_ratio=ffn_ratio,
            time_embedding_channels=time_embedding_channels,
            calendar_width=calendar_width,
            co2_mean=co2_mean,
            co2_std=co2_std,
            co2_reference_ppm=co2_reference_ppm,
        )
        self.n_latent_tokens, self.diffusion_steps = (
            n_latent_tokens,
            self.atmosphere.diffusion_steps,
        )
        self.sampler_timesteps = tuple(
            TIMESTEPS if sampler_timesteps is None else sampler_timesteps
        )
        if (
            len(self.sampler_timesteps) < 2
            or self.sampler_timesteps[0] != 999
            or self.sampler_timesteps[-1] != 0
            or any((type(t) is not int for t in self.sampler_timesteps))
            or any(
                (
                    a <= b
                    for a, b in zip(self.sampler_timesteps, self.sampler_timesteps[1:])
                )
            )
        ):
            raise ValueError("Sampler timesteps must descend from 999 to 0")

    def co2_keep_mask(self, batch_size, device):
        return torch.ones(batch_size, device=device, dtype=torch.bool)

    def _atmosphere_context(self, atmosphere_history, ocean_history, noisy_ocean):
        return torch.cat(
            (atmosphere_history, ocean_history.detach(), noisy_ocean.detach()), -1
        )

    def _ocean_context(self, ocean_history, atmosphere_history, noisy_atmosphere):
        return torch.cat(
            (ocean_history, atmosphere_history.detach(), noisy_atmosphere.detach()), -1
        )

    def terminal_noise(self, atmosphere_history, ocean_history, previous=(None, None)):
        atmosphere = ar1_noise(
            atmosphere_history[..., : self.atmosphere_latent_channels],
            previous[0],
            tau_months=self.atmosphere_tau,
        )
        ocean = ar1_noise(
            ocean_history[..., : self.ocean_latent_channels],
            previous[1],
            tau_months=self.ocean_tau,
        )
        return (atmosphere, ocean)

    def denoise(
        self,
        calendar,
        atmosphere_history,
        ocean_history,
        *,
        previous_noise=(None, None),
        noise=None,
        co2=None,
        co2_keep=None,
        guidance_scale=1.0,
    ):
        """Advance one month with attached gradients through all solver evaluations."""
        atmosphere_noise, ocean_noise = (
            self.terminal_noise(atmosphere_history, ocean_history, previous_noise)
            if noise is None
            else noise
        )
        atmosphere, ocean = denoise_paired_with_timesteps(
            self,
            calendar,
            atmosphere_history,
            ocean_history,
            timesteps=torch.tensor(
                self.sampler_timesteps, device=atmosphere_history.device
            ),
            method="dpmpp2m_midpoint",
            atmosphere_noise=atmosphere_noise,
            ocean_noise=ocean_noise,
            co2=co2,
            co2_keep=co2_keep,
            guidance_scale=guidance_scale,
        )
        return (atmosphere, ocean, atmosphere_noise, ocean_noise)

    @torch.no_grad()
    def sample(self, *args, **kwargs):
        """The identical one-month solver, without gradients."""
        return self.denoise(*args, **kwargs)
