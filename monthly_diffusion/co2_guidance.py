"""CO2 likelihood and candidate-state gradients for coupled latent diffusion.

This model recognizes CO2 in a candidate climate state; it does not forecast
CO2. Training and diagnostics live in scripts/train_co2_guidance.py.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .diffusion import noise_schedule


class CO2GuidanceRegressor(nn.Module):
    """CO2 scoring from candidate latents, in standardized log(CO2 / 280).

    The linear architecture reads only candidate coordinates and noise level.
    The original MLP defaults are retained for loading existing checkpoints.
    """

    def __init__(
        self,
        *,
        atmosphere_channels=8,
        ocean_channels=8,
        n_tokens=162,
        width=64,
        log_co2_mean=0.0,
        log_co2_std=1.0,
        minimum_std=0.05,
        condition_on_history=True,
        diffusion_steps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        architecture="mlp",
        uncertainty="learned",
    ):
        super().__init__()
        if (
            min(atmosphere_channels, ocean_channels, n_tokens, width, diffusion_steps)
            < 1
        ):
            raise ValueError("Network dimensions must be positive")
        if not all(math.isfinite(v) for v in (log_co2_mean, log_co2_std, minimum_std)):
            raise ValueError("CO2 normalization must be finite")
        if log_co2_std <= 0 or not 0 < minimum_std < 1:
            raise ValueError("Require positive CO2 scale and 0 < minimum_std < 1")
        if not 0 < beta_start <= beta_end < 1:
            raise ValueError("Require 0 < beta_start <= beta_end < 1")
        self.atmosphere_channels, self.ocean_channels = (
            atmosphere_channels,
            ocean_channels,
        )
        self.n_tokens, self.width = n_tokens, width
        self.log_co2_mean, self.log_co2_std = float(log_co2_mean), float(log_co2_std)
        self.minimum_std = float(minimum_std)
        self.condition_on_history = bool(condition_on_history)
        self.diffusion_steps = diffusion_steps
        self.beta_start, self.beta_end = float(beta_start), float(beta_end)
        if uncertainty not in ("learned", "noise_only"):
            raise ValueError("Uncertainty must be learned or noise_only")
        if architecture not in ("mlp", "linear"):
            raise ValueError("Architecture must be mlp or linear")
        if architecture == "linear" and (
            condition_on_history or uncertainty != "noise_only"
        ):
            raise ValueError(
                "The linear regressor uses only candidates and a fixed noise-dependent bandwidth"
            )
        self.architecture, self.uncertainty = architecture, uncertainty
        alpha, sigma = noise_schedule(diffusion_steps, beta_start, beta_end)
        self.register_buffer("alpha", alpha)
        self.register_buffer("sigma", sigma)
        state_size = n_tokens * (atmosphere_channels + ocean_channels)
        if architecture == "linear":
            self.linear_mean = nn.Linear(state_size, 1)
            nn.init.zeros_(self.linear_mean.weight)
            nn.init.zeros_(self.linear_mean.bias)
            self.register_buffer(
                "atmosphere_mean", torch.zeros(n_tokens, atmosphere_channels)
            )
            self.register_buffer("ocean_mean", torch.zeros(n_tokens, ocean_channels))
            return
        inputs = state_size * (3 if condition_on_history else 1) + 6 + 2
        self.linear_mean = nn.Linear(inputs, 1)
        self.mlp = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2 if uncertainty == "learned" else 1),
        )
        # Initially return the training prior: normalized mean 0, std 1.
        nn.init.zeros_(self.linear_mean.weight)
        nn.init.zeros_(self.linear_mean.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if uncertainty == "learned":
            with torch.no_grad():
                self.mlp[-1].bias[1] = math.log(math.expm1(1 - minimum_std))

    @torch.no_grad()
    def fit_input_mean(self, atmosphere, ocean):
        """Fixed training-period centering; these buffers are not learned weights."""
        if self.architecture != "linear":
            raise ValueError("Input centering is for the linear regressor")
        self.atmosphere_mean.copy_(atmosphere.mean(0))
        self.ocean_mean.copy_(ocean.mean(0))

    def noise_levels(self, timestep, like):
        """t=0..999 matches diffusion; t=-1 explicitly means a clean state."""
        t = torch.as_tensor(timestep, device=like.device, dtype=torch.long)
        if t.ndim == 0:
            t = t.expand(like.shape[0])
        if (
            t.shape != (like.shape[0],)
            or (t < -1).any()
            or (t >= self.diffusion_steps).any()
        ):
            raise ValueError(
                "Supply one valid diffusion timestep per sample (or -1 for clean)"
            )
        alpha = self.alpha[t.clamp_min(0)].to(like)
        sigma = self.sigma[t.clamp_min(0)].to(like)
        return torch.where(t == -1, 1.0, alpha), torch.where(t == -1, 0.0, sigma)

    def add_noise(self, state, timestep, noise=None):
        alpha, sigma = self.noise_levels(timestep, state)
        noise = torch.randn_like(state) if noise is None else noise
        return alpha[:, None, None] * state + sigma[:, None, None] * noise

    def forward(
        self,
        atmosphere,
        ocean,
        calendar=None,
        timestep=None,
        atmosphere_history=None,
        ocean_history=None,
    ):
        """Return mean/bandwidth in normalized log-CO2 units, one per sample.

        Linear architecture: only candidates [batch, node, channel] and timestep.
        Legacy MLP histories: the same shape with
        current and previous months concatenated along channel, as in the DiT.
        Calendar: current/previous/target sin-cos features, shape [batch, 6].
        """
        batch = atmosphere.shape[0]
        if atmosphere.shape != (
            batch,
            self.n_tokens,
            self.atmosphere_channels,
        ) or ocean.shape != (batch, self.n_tokens, self.ocean_channels):
            raise ValueError("Candidate latent shape differs from the fitted regressor")
        if timestep is None:
            raise ValueError("Supply the diffusion timestep")
        alpha, sigma = self.noise_levels(timestep, atmosphere)
        if self.architecture == "linear":
            # No calendar, history, pooling or hidden layers. Subtract alpha
            # times the training mean because the candidate is already noised.
            a = atmosphere - alpha[:, None, None] * self.atmosphere_mean
            o = ocean - alpha[:, None, None] * self.ocean_mean
            inputs = torch.cat((a.flatten(1), o.flatten(1)), dim=-1)
            value = F.linear(
                inputs / math.sqrt(inputs.shape[-1]), self.linear_mean.weight
            ).squeeze(-1)
            # Fade toward the training CO2 mean as the candidate becomes pure
            # noise. This uses the known schedule, with no extra parameters.
            mean = alpha * value + alpha.square() * self.linear_mean.bias[0]
            std = (self.minimum_std**2 + sigma.square()).sqrt()
            return mean, std
        if calendar is None or calendar.shape != (batch, 6):
            raise ValueError("Calendar must have shape (batch, 6)")
        features = [atmosphere.flatten(1), ocean.flatten(1)]
        if self.condition_on_history:
            if atmosphere_history is None or ocean_history is None:
                raise ValueError("This regressor requires both climate histories")
            if atmosphere_history.shape != (
                batch,
                self.n_tokens,
                2 * self.atmosphere_channels,
            ) or ocean_history.shape != (batch, self.n_tokens, 2 * self.ocean_channels):
                raise ValueError("History shape differs from the fitted regressor")
            features += [atmosphere_history.flatten(1), ocean_history.flatten(1)]
        features += [calendar, torch.stack((alpha, sigma), dim=-1)]
        inputs = torch.cat(features, dim=-1)
        if self.uncertainty == "learned":
            update, raw_std = self.mlp(inputs).unbind(-1)
            std = self.minimum_std + F.softplus(raw_std)
        else:
            update = self.mlp(inputs).squeeze(-1)
            # A conservative guidance bandwidth, not a learned/calibrated error
            # bar. It cannot shrink to improve the training objective, and has
            # no candidate gradient that guidance could exploit by inflating it.
            std = (self.minimum_std**2 + sigma.square()).sqrt()
        # A fixed dimension scale keeps the linear path's first optimizer step
        # modest; it does not remove any sample's mean or amplitude.
        mean = (
            self.linear_mean(inputs / math.sqrt(inputs.shape[-1])).squeeze(-1) + update
        )
        return mean, std

    def normalize_co2(self, ppm, like):
        value = torch.as_tensor(ppm, device=like.device, dtype=like.dtype)
        if value.ndim == 0:
            value = value.expand(like.shape[0])
        if (
            value.shape != (like.shape[0],)
            or not torch.isfinite(value).all()
            or (value <= 0).any()
        ):
            raise ValueError(
                "CO2 must be positive finite ppm, scalar or shape (batch,)"
            )
        return (torch.log(value / 280.0) - self.log_co2_mean) / self.log_co2_std

    def log_prob(
        self,
        co2,
        atmosphere,
        ocean,
        calendar=None,
        timestep=None,
        atmosphere_history=None,
        ocean_history=None,
    ):
        """Gaussian log density in standardized log-CO2 coordinates.

        The change-of-variables factor to ppm does not depend on the candidate
        latents, so omitting it leaves the guidance gradient unchanged.
        """
        mean, std = self(
            atmosphere, ocean, calendar, timestep, atmosphere_history, ocean_history
        )
        target = self.normalize_co2(co2, mean)
        return (
            -0.5 * ((target - mean) / std).square()
            - std.log()
            - 0.5 * math.log(2 * math.pi)
        )

    def mean_ppm(self, mean, std):
        """Mean concentration of the predicted lognormal distribution, in ppm."""
        log_mean = self.log_co2_mean + self.log_co2_std * mean
        log_std = self.log_co2_std * std
        return 280.0 * torch.exp(log_mean + 0.5 * log_std.square())

    def candidate_gradients(
        self,
        co2,
        atmosphere,
        ocean,
        calendar=None,
        timestep=None,
        atmosphere_history=None,
        ocean_history=None,
    ):
        """Return d log p(CO2 | candidate, context) / d candidate for both fields.

        Works inside torch.no_grad() sampling. History is held fixed; no network
        parameter gradients are accumulated. Solver-specific scaling is left
        to the sampler: these are score gradients, not v-prediction corrections.
        """
        with torch.enable_grad():
            a = atmosphere.detach().requires_grad_(True)
            o = ocean.detach().requires_grad_(True)
            ah = None if atmosphere_history is None else atmosphere_history.detach()
            oh = None if ocean_history is None else ocean_history.detach()
            month = None if calendar is None else calendar.detach()
            logp = self.log_prob(co2, a, o, month, timestep, ah, oh)
            gradients = torch.autograd.grad(logp.sum(), (a, o))
        return tuple(g.detach() for g in gradients)


def guidance_parameters(model):
    """Constructor values for checkpoint serialization, not a user-facing config."""
    parameters = {
        name: getattr(model, name)
        for name in (
            "atmosphere_channels",
            "ocean_channels",
            "n_tokens",
            "width",
            "log_co2_mean",
            "log_co2_std",
            "minimum_std",
            "condition_on_history",
            "diffusion_steps",
            "beta_start",
            "beta_end",
        )
    }
    # Omit defaults so the original full-field regressor remains loadable and
    # its saved setup/resume identity stays unchanged.
    if model.architecture != "mlp":
        parameters["architecture"] = model.architecture
        parameters.pop("width")  # the linear readout has no hidden width
    if model.uncertainty != "learned":
        parameters["uncertainty"] = model.uncertainty
    return parameters
