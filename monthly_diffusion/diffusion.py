"""Coupled latent diffusion, from attention blocks through the complete sampler.

Histories are [current, previous] along channels. Calendar is current/previous/
target month sin/cos. Optional target-month CO2 enters through FiLM (the default)
or as extra history-context features (co2_conditioning="input").
Conditioning dropout and CFG remove only CO2, retaining history and calendar.
denoise() keeps gradients;
sample() uses the same solver without gradients for inference.
Optional spatial normalization acts only on each completed clean monthly sample,
before it becomes history or is decoded. Noise and intermediate solver states
retain the ordinary diffusion distribution.
"""

from __future__ import annotations
import math
from enum import Enum
from typing import Literal
import torch
from torch import nn
from .spherical_unet import (
    SphericalUNet,
    default_unet_levels,
    MeshResidualBlock,
    ConditionedNorm,
)
from .autoencoder import SpatialLatentNormalization, FixedTransfer, RefinementBlock
from .ecc import PaddedECC
from .mesh import (
    make_rotated_icosphere,
    build_mesh_adjacency_map,
    build_k_hop_mesh_map,
    build_radius_map,
    build_barycentric_map,
)

TIMESTEPS = (999, 674, 373, 120, 29, 6, 0)


def noise_schedule(steps=1000, beta_start=1e-4, beta_end=2e-2):
    """Signal/noise amplitudes shared by diffusion and its guidance regressor."""
    betas = torch.linspace(beta_start, beta_end, steps)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)
    return torch.sqrt(alpha_bar), torch.sqrt(1.0 - alpha_bar)


class FeedForward(nn.Module):
    def __init__(self, width: int, ratio: float):
        super().__init__()
        hidden = max(1, int(round(width * ratio)))
        self.net = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FiLM(nn.Module):
    """Feature-wise affine conditioning initialized as an identity map."""

    def __init__(self, width: int, cond_width: int):
        super().__init__()
        self.projection = nn.Linear(cond_width, 2 * width)
        nn.init.normal_(self.projection.weight, std=1.0e-3)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.projection(cond).chunk(2, dim=-1)
        return x * (1.0 + scale.unsqueeze(-2)) + shift.unsqueeze(-2)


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
            nn.init.normal_(head.weight, std=1e-3)
            nn.init.zeros_(head.bias)

    def forward(self, x, condition):
        month, noise, co2 = condition
        month_scale, month_shift = self.month(month).chunk(2, -1)
        noise_scale, noise_shift = self.noise_level(noise).chunk(2, -1)
        scale = 1 + month_scale + noise_scale
        shift = month_shift + noise_shift + self.co2_shift(co2)
        if x.ndim == 3:
            scale, shift = scale[:, None], shift[:, None]
        elif x.ndim != 2:
            raise ValueError("FiLM expects global vectors or node features")
        return x * scale + shift


class FrozenDiTBlock(nn.Module):
    """Original MDv1 block: raw attention skips, then one affine FiLM.

    Calendar and diffusion-noise conditioning act once, after cross-attention.
    LayerNorm feeds the learned updates; it does not replace their skip state.
    This is a native implementation, independent of the old frozen package.
    """

    def __init__(self, width, n_heads, ffn_ratio, *, calendar_width=None):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = FeedForward(width, ffn_ratio)
        self.film = (
            FiLM(width, width)
            if calendar_width is None
            else CalendarFiLM(width, calendar_width)
        )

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
        width=132,
        depth=4,
        n_heads=4,
        ffn_ratio=1.55,
        time_embedding_channels=64,
        calendar_width=None,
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
        self.forcing_mlp = (
            nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))
            if calendar_width is None
            else nn.Sequential(
                nn.Linear(36, calendar_width),
                nn.SiLU(),
                nn.Linear(calendar_width, calendar_width),
                nn.SiLU(),
            )
        )
        self.blocks = nn.ModuleList(
            FrozenDiTBlock(width, n_heads, ffn_ratio, calendar_width=calendar_width)
            for _ in range(depth)
        )
        self.output_norm = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, latent_channels)

    def forward(self, noisy_latent, calendar, history, timestep, co2_condition=None):
        identity = self.token_identity.to(dtype=noisy_latent.dtype)[None]
        x = self.input_proj(noisy_latent) + identity
        context = self.context_proj(history) + identity
        # Same sinusoidal diffusion-time embedding as the original model.
        half = (self.time_embedding_channels + 1) // 2
        frequency = torch.arange(
            half, device=noisy_latent.device, dtype=noisy_latent.dtype
        )
        frequency = torch.exp(-math.log(10_000.0) * frequency / max(half - 1, 1))
        phase = timestep.to(dtype=noisy_latent.dtype)[:, None] * frequency[None]
        embedding = torch.cat((phase.sin(), phase.cos()), -1)[
            :, : self.time_embedding_channels
        ]
        if self.calendar_width is not None:
            if co2_condition is None:
                raise ValueError(
                    "Factorized frozen DiT requires a CO2 or null embedding"
                )
            condition = (
                self.forcing_mlp(calendar_one_hot(calendar)),
                self.time_mlp(embedding),
                co2_condition,
            )
        else:
            condition = self.time_mlp(embedding) + self.forcing_mlp(calendar)
        if self.calendar_width is None and co2_condition is not None:
            # Target-month CO2 joins the existing FiLM condition. Latent inputs,
            # attention, skips and the whole-state affine FiLM stay unchanged.
            condition = condition + co2_condition
        for block in self.blocks:
            x = block(x, context, condition)
        return self.output_proj(self.output_norm(x))


class FactorizedMeshRefiner(RefinementBlock):
    """The AE's ECC + channel MLP, with whole-state factorized conditioning.

    Like the latest DiT: normalize only the learned spatial update, add it to
    the raw state, apply FiLM to that accumulated state, then add the MLP update.
    The inherited ECC and MLP are exactly the operators used in AE refiners.
    """

    def __init__(self, width, edge_channels, mlp_ratio, calendar_width):
        super().__init__(width, edge_channels, mlp_ratio)
        self.spatial_norm = nn.LayerNorm(width)
        self.film = CalendarFiLM(width, calendar_width)

    def forward(self, features, condition, mapping):
        features = self.spatial(self.spatial_norm(features), features, mapping)
        features = self.film(features, condition)
        return features + self.mlp(self.norm(features))


class MeshRefinerDenoiser(nn.Module):
    """A single-resolution spherical ECC denoiser, with no attention.

    Project the noisy candidate and its coupled/history context at each node,
    then apply repeated AE refiner blocks on a fixed k-hop graph. Keep separate
    calendar, noise and CO2 embeddings, like the factorized-calendar DiT.
    All latent nodes participate; physical ocean masks are handled by the AEs.
    """

    def __init__(
        self,
        *,
        latent_channels,
        condition_channels,
        n_latent_tokens,
        width,
        depth,
        ffn_ratio,
        time_embedding_channels,
        calendar_width,
        mesh_hops,
        mesh_rotation,
    ):
        super().__init__()
        for name, value in (
            ("depth", depth),
            ("width", width),
            ("time_embedding_channels", time_embedding_channels),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(ffn_ratio) or int(width * ffn_ratio) < 1:
            raise ValueError("Require a positive refiner MLP width")
        level = 0
        while 10 * 4**level + 2 < n_latent_tokens:
            level += 1
        if 10 * 4**level + 2 != n_latent_tokens:
            raise ValueError("Mesh refiners require icosphere latent nodes")
        self.mesh_level = level
        self.mesh_rotation = tuple(mesh_rotation)
        self.mesh_hops = mesh_hops
        self.calendar_width = calendar_width
        self.time_embedding_channels = time_embedding_channels
        mesh, faces = make_rotated_icosphere(level, rotation_degrees=mesh_rotation)
        self.register_buffer("xyz", mesh.xyz.clone(), persistent=False)
        self.neighbors = build_k_hop_mesh_map(mesh, faces, hops=mesh_hops)
        self.input_proj = nn.Linear(latent_channels + condition_channels, width)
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
            FactorizedMeshRefiner(
                width, self.neighbors.edge_set.edge_attr_dim, ffn_ratio, calendar_width
            )
            for _ in range(depth)
        )
        self.output_norm = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, latent_channels)

    def forward(self, noisy_latent, calendar, history, timestep, co2_condition):
        features = self.input_proj(torch.cat((noisy_latent, history), dim=-1))
        features = features + self.token_identity.to(noisy_latent)[None]
        half = (self.time_embedding_channels + 1) // 2
        frequency = torch.arange(
            half, device=noisy_latent.device, dtype=noisy_latent.dtype
        )
        frequency = torch.exp(-math.log(10_000.0) * frequency / max(half - 1, 1))
        phase = timestep.to(noisy_latent.dtype)[:, None] * frequency[None]
        embedding = torch.cat((phase.sin(), phase.cos()), -1)[
            :, : self.time_embedding_channels
        ]
        condition = (
            self.forcing_mlp(calendar_one_hot(calendar)),
            self.time_mlp(embedding),
            co2_condition,
        )
        for block in self.blocks:
            features = block(features, condition, self.neighbors)
        return self.output_proj(self.output_norm(features))


class LowRankMLPDenoiser(nn.Module):
    """Flatten each component, apply one or two FiLM/SiLU layers, then unflatten.

    The noisy state has L = nodes * channels coordinates. Its L->H projection
    receives an additive projection of the flattened history/coupled context.
    There are no skips, normalization layers, attention, or node embeddings:
    the dense input/output weights identify each fixed node/channel coordinate.
    H controls state capacity independently of the conditioning embedding widths.
    If H < L, the final affine map restricts predictions to a low-rank subspace.
    """

    def __init__(
        self,
        *,
        latent_channels,
        condition_channels,
        n_latent_tokens,
        width,
        time_embedding_channels,
        calendar_width,
        depth=2,
        noise_width=None,
        co2_width=None,
    ):
        super().__init__()
        noise_width = width if noise_width is None else noise_width
        co2_width = width if co2_width is None else co2_width
        if type(depth) is not int or depth not in (1, 2):
            raise ValueError("MLP depth must be one or two hidden layers")
        for name, value in (
            ("latent_channels", latent_channels),
            ("condition_channels", condition_channels),
            ("n_latent_tokens", n_latent_tokens),
            ("width", width),
            ("time_embedding_channels", time_embedding_channels),
            ("calendar_width", calendar_width),
            ("noise_width", noise_width),
            ("co2_width", co2_width),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.latent_channels = latent_channels
        self.n_latent_tokens = n_latent_tokens
        self.time_embedding_channels = time_embedding_channels
        self.calendar_width = calendar_width
        self.noise_width = noise_width
        self.co2_width = co2_width
        self.depth = depth
        self.input_proj = nn.Linear(n_latent_tokens * latent_channels, width)
        self.context_proj = nn.Linear(
            n_latent_tokens * condition_channels, width, bias=False
        )
        self.hidden_proj = nn.Linear(width, width) if depth == 2 else nn.Identity()
        self.film = nn.ModuleList(
            CalendarFiLM(
                width, calendar_width, noise_width=noise_width, co2_width=co2_width
            )
            for _ in range(depth)
        )
        self.activation = nn.SiLU()
        self.output_proj = nn.Linear(width, n_latent_tokens * latent_channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_channels, noise_width),
            nn.SiLU(),
            nn.Linear(noise_width, noise_width),
        )
        self.forcing_mlp = nn.Sequential(
            nn.Linear(36, calendar_width),
            nn.SiLU(),
            nn.Linear(calendar_width, calendar_width),
            nn.SiLU(),
        )

    def forward(self, noisy_latent, calendar, history, timestep, co2_condition):
        # Node-major order is identical when flattening the inputs and restoring
        # the output. Histories retain the sampler's current/previous ordering.
        hidden = self.input_proj(noisy_latent.flatten(1))
        hidden = hidden + self.context_proj(history.flatten(1))
        half = (self.time_embedding_channels + 1) // 2
        frequency = torch.arange(half, device=hidden.device, dtype=hidden.dtype)
        frequency = torch.exp(-math.log(10_000.0) * frequency / max(half - 1, 1))
        phase = timestep.to(hidden.dtype)[:, None] * frequency[None]
        embedding = torch.cat((phase.sin(), phase.cos()), -1)[
            :, : self.time_embedding_channels
        ]
        condition = (
            self.forcing_mlp(calendar_one_hot(calendar)),
            self.time_mlp(embedding),
            co2_condition,
        )
        hidden = self.activation(self.film[0](hidden, condition))
        if self.depth == 2:
            hidden = self.hidden_proj(hidden)
            hidden = self.activation(self.film[1](hidden, condition))
        return self.output_proj(hidden).reshape(
            noisy_latent.shape[0], self.n_latent_tokens, self.latent_channels
        )


class GatedFiLM(nn.Module):
    """Condition one residual branch and learn how much of its update to add.

    Zero initialization makes FiLM an identity and the gate zero: the block
    starts as a skip connection. Gates are learned per sample and channel.
    """

    def __init__(self, width, cond_width):
        super().__init__()
        self.projection = nn.Linear(cond_width, 3 * width)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x, cond):
        scale, shift, gate = self.projection(cond).chunk(3, dim=-1)
        return x * (1 + scale[:, None]) + shift[:, None], gate[:, None]


class DiTBlock(nn.Module):
    """Attention/MLP updates with optional conditioning inside the residual branches."""

    def __init__(
        self,
        width: int,
        n_heads: int,
        ffn_ratio: float,
        cond_width: int,
        *,
        residual_film_only=False,
        gated_branch_film=False,
    ):
        super().__init__()
        if gated_branch_film and not residual_film_only:
            raise ValueError("gated_branch_film requires residual_film_only=True")
        self.residual_film_only = bool(residual_film_only)
        self.gated_branch_film = bool(gated_branch_film)
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = FeedForward(width, ffn_ratio)
        if gated_branch_film:
            self.self_film = GatedFiLM(width, cond_width)
            self.cross_film = GatedFiLM(width, cond_width)
            self.ffn_film = GatedFiLM(width, cond_width)
        else:
            self.film = FiLM(width, cond_width)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        if getattr(self, "gated_branch_film", False):
            h, gate = self.self_film(self.self_norm(x), cond)
            h, _ = self.self_attention(h, h, h, need_weights=False)
            x = x + gate * h
            q, gate = self.cross_film(self.cross_norm(x), cond)
            kv = self.context_norm(context)
            h, _ = self.cross_attention(q, kv, kv, need_weights=False)
            x = x + gate * h
            h, gate = self.ffn_film(self.ffn_norm(x), cond)
            return x + gate * self.ffn(h)

        if self.residual_film_only:
            # Only the learned updates see normalized/conditioned features.
            # The same FiLM is reused within this block, keeping its size fixed.
            h = self.film(self.self_norm(x), cond)
            h, _ = self.self_attention(h, h, h, need_weights=False)
            x = x + h
            q = self.film(self.cross_norm(x), cond)
            kv = self.context_norm(context)
            h, _ = self.cross_attention(q, kv, kv, need_weights=False)
            x = x + h
            return x + self.ffn(self.film(self.ffn_norm(x), cond))

        # Preserve the original architecture for existing checkpoints.
        h = self.self_norm(x)
        h, _ = self.self_attention(h, h, h, need_weights=False)
        x = x + h
        q = self.cross_norm(x)
        kv = self.context_norm(context)
        h, _ = self.cross_attention(q, kv, kv, need_weights=False)
        x = x + h
        x = self.film(x, cond)
        return x + self.ffn(self.ffn_norm(x))


class FactorizedFiLM(nn.Module):
    """Frozen-AE style conditioning, with a separate diffusion-noise term.

    Statics give node/channel scale and shift. Calendar and noise level give
    channel-only scale and shift. CO2 contributes a linear channel direction
    AFTER SiLU. The DiT block chooses whether this also conditions its skip.
    """

    def __init__(self, width):
        super().__init__()
        self.static = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 2 * width)
        )
        self.calendar = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.noise_level = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.co2_shift = nn.Linear(1, width, bias=False)
        self.null_co2 = nn.Parameter(torch.zeros(width))
        for branch in (self.static, self.calendar, self.noise_level):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
        nn.init.zeros_(self.co2_shift.weight)

    def modulation(self, statics, calendar, noise_level, co2_features):
        """Compute once per block/forward; reuse for its three residual branches."""
        gs, bs = self.static(statics).chunk(2, -1)
        gm, bm = self.calendar(calendar).chunk(2, -1)
        gt, bt = self.noise_level(noise_level).chunk(2, -1)
        scale = 1 + gs[None] + gm[:, None] + gt[:, None]
        shift = bs[None] + bm[:, None] + bt[:, None]
        value, present = co2_features[:, :1], co2_features[:, 1:].bool()
        co2 = torch.where(present, self.co2_shift(value), self.null_co2[None])
        return scale, shift, co2[:, None]

    def forward(self, normalized_features, terms):
        scale, shift, co2 = terms
        return torch.nn.functional.silu(normalized_features * scale + shift) + co2


class FactorizedDiTBlock(DiTBlock):
    """Factorized conditioning on the updates alone or on the whole hidden path.

    Residual-only mode uses ``x + update(FiLM(LayerNorm(x)))``. Full-path mode
    uses ``h + update(h)`` with ``h = FiLM(LayerNorm(x))`` at each sublayer.
    Both modes use exactly the same trainable parameters.
    """

    def __init__(self, width, n_heads, ffn_ratio, *, residual_film_only=True):
        super().__init__(
            width, n_heads, ffn_ratio, width, residual_film_only=residual_film_only
        )
        # The conditioner supplies affine terms, as in frozen's AE conditioner.
        self.self_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.cross_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.ffn_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.film = FactorizedFiLM(width)

    def forward(self, x, context, calendar, noise_level, co2_features, statics):
        terms = self.film.modulation(statics, calendar, noise_level, co2_features)
        h = self.film(self.self_norm(x), terms)
        if not self.residual_film_only:
            x = h
        h, _ = self.self_attention(h, h, h, need_weights=False)
        x = x + h
        q = self.film(self.cross_norm(x), terms)
        if not self.residual_film_only:
            x = q
        kv = self.context_norm(context)
        h, _ = self.cross_attention(q, kv, kv, need_weights=False)
        x = x + h
        h = self.film(self.ffn_norm(x), terms)
        if not self.residual_film_only:
            x = h
        return x + self.ffn(h)


class MeshDiT(nn.Module):
    """Residual ECC down to M1, global attention, residual ECC back to M2.

    Both self-attention and history cross-attention use 42 tokens. A fine-mesh
    skip retains all 162 nodes. Transfers are fixed pooling/interpolation plus
    learned ECC updates; normalization and FiLM touch only learned branches.
    Geometry is constructed once, in the same ordering/rotation as the AE.
    """

    def __init__(self, width, depth, n_heads, ffn_ratio, mesh_rotation, refiners=0):
        super().__init__()
        if not isinstance(refiners, int) or refiners < 0:
            raise ValueError("mesh_refiners must be a nonnegative integer")
        self.refiners = refiners
        self.mesh_rotation = tuple(mesh_rotation)
        fine, fine_faces = make_rotated_icosphere(2, rotation_degrees=mesh_rotation)
        self.register_buffer("xyz", fine.xyz.clone(), persistent=False)
        coarse, coarse_faces = make_rotated_icosphere(1, rotation_degrees=mesh_rotation)
        self.neighbors = build_mesh_adjacency_map(fine, fine_faces, bidirectional=True)
        self.down_map = build_radius_map(
            fine,
            coarse,
            radius_meters="auto",
            auto_radius_graph="target",
            name="dit_m2_to_m1",
        )
        self.up_map = build_barycentric_map(coarse, coarse_faces, fine)
        # These small, dense latent meshes have no validity masks. Store the
        # fixed transfers as matrices (42 x 162 and 162 x 42), so each application
        # is one matmul instead of gathering/scattering individual edges.
        for name, mapping in (
            ("pool_weights", self.down_map),
            ("up_weights", self.up_map),
        ):
            weights = FixedTransfer(mapping)(torch.eye(mapping.n_source)[None])[0]
            self.register_buffer(name, weights, persistent=False)
        edge_channels = self.neighbors.edge_set.edge_attr_dim
        # Optional fine-mesh refinement; the minimal hybrid uses transfers only.
        self.before = nn.ModuleList(
            MeshResidualBlock(width, edge_channels, width, ffn_ratio)
            for _ in range(refiners)
        )
        self.after = nn.ModuleList(
            MeshResidualBlock(width, edge_channels, width, ffn_ratio)
            for _ in range(refiners)
        )
        self.down_norm = ConditionedNorm(width, width)
        self.up_norm = ConditionedNorm(width, width)
        self.down = PaddedECC(
            width,
            width,
            self.down_map.edge_set.edge_attr_dim,
            width,
            residual=False,
            aggregation="mean",
        )
        self.up = PaddedECC(
            width,
            width,
            self.up_map.edge_set.edge_attr_dim,
            width,
            residual=False,
            aggregation="mean",
        )
        # Start transfers as ordinary pooling/interpolation, as in the AE.
        for transfer in (self.down, self.up):
            nn.init.zeros_(transfer.out_proj.weight)
            nn.init.zeros_(transfer.out_proj.bias)
        self.blocks = nn.ModuleList(
            DiTBlock(width, n_heads, ffn_ratio, width, residual_film_only=True)
            for _ in range(depth)
        )

    def pool(self, features):
        return self.pool_weights.to(features) @ features

    def interpolate(self, features):
        return self.up_weights.to(features) @ features

    def forward(self, features, context, condition):
        fine = features
        for block in self.before:
            fine = block(fine, condition, self.neighbors)
        coarse = self.pool(fine) + self.down(
            self.down_norm(fine, condition), None, self.down_map
        )
        context = self.pool(context)
        for block in self.blocks:
            coarse = block(coarse, context, condition)
        restored = self.interpolate(coarse) + self.up(
            self.up_norm(coarse, condition), None, self.up_map
        )
        result = fine + restored
        for block in self.after:
            result = block(result, condition, self.neighbors)
        return result


class LatentDiffusion(nn.Module):
    """A selectable denoiser with shared conditioning, noise schedule, CFG and sampler."""

    def __init__(
        self,
        *,
        latent_channels=4,
        n_latent_tokens=162,
        condition_channels=20,
        width=132,
        n_forcings=6,
        depth=4,
        n_heads=4,
        ffn_ratio=1.55,
        diffusion_steps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        time_embedding_channels=64,
        condition_on_co2=False,
        co2_conditioning="film",
        co2_mean=0.0,
        co2_std=1.0,
        co2_transform="standardized",
        co2_reference_ppm=280.0,
        denoiser="dit",
        mesh_refiners=0,
        unet_mesh_levels=None,
        mesh_rotation=(17.0, 23.0, 11.0),
        unet_blocks=2,
        small_mesh_attention=1,
        normalize_latent_samples=False,
        residual_film_only=False,
        context_bypass=False,
        gated_branch_film=False,
        spherical_position=False,
        factorized_film=False,
        static_fields=None,
        calendar_width=256,
        mesh_hops=3,
        noise_width=None,
        co2_width=None,
    ):
        super().__init__()
        if denoiser != "low_rank_mlp" and (
            noise_width is not None or co2_width is not None
        ):
            raise ValueError("Separate noise_width/co2_width are currently MLP options")
        self.factorized_film = bool(factorized_film)
        if factorized_film:
            if (
                denoiser != "dit"
                or gated_branch_film
                or not condition_on_co2
                or co2_conditioning != "film"
            ):
                raise ValueError(
                    "Factorized FiLM requires a full DiT, CO2 FiLM, and no gates"
                )
            if static_fields is None:
                raise ValueError(
                    "Factorized FiLM requires pooled static_fields [node, 2]"
                )
            statics = (
                torch.as_tensor(static_fields, dtype=torch.float32).detach().clone()
            )
            if (
                statics.shape != (n_latent_tokens, 2)
                or not torch.isfinite(statics).all()
            ):
                raise ValueError("static_fields must be finite [n_latent_tokens, 2]")
            self.register_buffer("static_fields", statics, persistent=False)
            self.mesh_rotation = tuple(mesh_rotation)
        if denoiser not in (
            "dit",
            "frozen_dit",
            "factorized_frozen_dit",
            "factorized_mesh_refiner",
            "low_rank_mlp",
            "unet",
            "mesh_dit",
        ):
            raise ValueError("Unknown denoiser architecture")
        if denoiser in (
            "factorized_frozen_dit",
            "factorized_mesh_refiner",
            "low_rank_mlp",
        ):
            if (
                not condition_on_co2
                or type(calendar_width) is not int
                or calendar_width < 1
            ):
                raise ValueError(
                    "Factorized denoisers need CO2 conditioning and positive calendar_width"
                )
        if denoiser in (
            "frozen_dit",
            "factorized_frozen_dit",
            "factorized_mesh_refiner",
            "low_rank_mlp",
        ) and (
            co2_conditioning != "film"
            or static_fields is not None
            or factorized_film
            or residual_film_only
            or context_bypass
            or gated_branch_film
            or spherical_position
            or normalize_latent_samples
            or n_forcings != 6
        ):
            raise ValueError(
                "frozen_dit uses only six calendar features, noise level and optional CO2 FiLM; disable other experimental conditioning/bypasses"
            )
        if denoiser == "mesh_dit" and (
            n_latent_tokens != 162 or not residual_film_only
        ):
            raise ValueError(
                "mesh_dit requires M2 (162 tokens) and residual_film_only=True"
            )
        if residual_film_only and denoiser not in ("dit", "mesh_dit"):
            raise ValueError("residual_film_only is a DiT option")
        if context_bypass and denoiser != "dit":
            raise ValueError("context_bypass is a DiT option")
        if context_bypass and not residual_film_only:
            raise ValueError("context_bypass requires residual_film_only=True")
        if (gated_branch_film or spherical_position) and denoiser != "dit":
            raise ValueError("gated_branch_film and spherical_position are DiT options")
        if gated_branch_film and not residual_film_only:
            raise ValueError("gated_branch_film requires residual_film_only=True")
        self.denoiser, self.n_heads = denoiser, n_heads
        self.residual_film_only = bool(residual_film_only)
        self.context_bypass = bool(context_bypass)
        self.gated_branch_film = bool(gated_branch_film)
        self.spherical_position = bool(spherical_position)
        self.normalize_latent_samples = bool(normalize_latent_samples)
        self.sample_normalizer = (
            SpatialLatentNormalization() if normalize_latent_samples else nn.Identity()
        )
        self.latent_channels = latent_channels
        self.n_latent_tokens = n_latent_tokens
        self.condition_channels = condition_channels
        self.hidden_channels = width
        self.n_forcings = n_forcings
        self.n_layers = depth
        self.diffusion_steps = diffusion_steps
        self.time_embedding_channels = time_embedding_channels
        self.condition_on_co2 = bool(condition_on_co2)
        self.co2_conditioning = co2_conditioning
        if co2_conditioning not in ("film", "input"):
            raise ValueError("co2_conditioning must be film or input")
        if co2_conditioning == "input" and not self.condition_on_co2:
            raise ValueError("Input CO2 conditioning requires condition_on_co2=True")
        # The second feature says whether CO2 is present. Dropping CO2 must not
        # look like a real 280 ppm input, whose log ratio is also zero.
        context_channels = condition_channels + (
            2 if co2_conditioning == "input" else 0
        )
        self.co2_mean, self.co2_std = float(co2_mean), float(co2_std)
        self.co2_transform = co2_transform
        self.co2_reference_ppm = float(co2_reference_ppm)
        if co2_transform not in ("standardized", "log_ratio"):
            raise ValueError("CO2 transform must be standardized or log_ratio")
        if not math.isfinite(self.co2_reference_ppm) or self.co2_reference_ppm <= 0:
            raise ValueError("CO2 reference must be positive and finite")
        if (
            not math.isfinite(self.co2_mean)
            or not math.isfinite(self.co2_std)
            or self.co2_std <= 0
        ):
            raise ValueError("CO2 normalization needs a finite mean and positive std")

        if denoiser in (
            "frozen_dit",
            "factorized_frozen_dit",
            "factorized_mesh_refiner",
            "low_rank_mlp",
        ):
            if denoiser == "low_rank_mlp":
                self.n_heads = 0
                self.network = LowRankMLPDenoiser(
                    latent_channels=latent_channels,
                    condition_channels=condition_channels,
                    n_latent_tokens=n_latent_tokens,
                    width=width,
                    time_embedding_channels=time_embedding_channels,
                    calendar_width=calendar_width,
                    depth=depth,
                    noise_width=noise_width,
                    co2_width=co2_width,
                )
            elif denoiser == "factorized_mesh_refiner":
                self.n_heads = 0  # The graph architecture has no attention heads.
                self.network = MeshRefinerDenoiser(
                    latent_channels=latent_channels,
                    condition_channels=condition_channels,
                    n_latent_tokens=n_latent_tokens,
                    width=width,
                    depth=depth,
                    ffn_ratio=ffn_ratio,
                    time_embedding_channels=time_embedding_channels,
                    calendar_width=calendar_width,
                    mesh_hops=mesh_hops,
                    mesh_rotation=mesh_rotation,
                )
            else:
                self.network = FrozenDiT(
                    latent_channels=latent_channels,
                    n_latent_tokens=n_latent_tokens,
                    condition_channels=condition_channels,
                    width=width,
                    depth=depth,
                    n_heads=n_heads,
                    ffn_ratio=ffn_ratio,
                    time_embedding_channels=time_embedding_channels,
                    calendar_width=(
                        calendar_width if denoiser == "factorized_frozen_dit" else None
                    ),
                )
            if self.condition_on_co2:
                co2_features = (
                    self.network.co2_width if denoiser == "low_rank_mlp" else width
                )
                self.co2_mlp = nn.Sequential(
                    nn.Linear(1, co2_features),
                    nn.SiLU(),
                    nn.Linear(co2_features, co2_features),
                )
                self.null_co2 = nn.Parameter(torch.zeros(co2_features))
            alpha, sigma = noise_schedule(diffusion_steps, beta_start, beta_end)
            self.register_buffer("alpha", alpha, persistent=False)
            self.register_buffer("sigma", sigma, persistent=False)
            return

        if denoiser in ("dit", "mesh_dit"):
            self.input_proj = nn.Linear(latent_channels, width)
            self.context_proj = nn.Linear(context_channels, width)
            self.token_identity = nn.Parameter(
                torch.randn(n_latent_tokens, width) * 0.02
            )
            if spherical_position:
                # Match the AE's actual vertex order and Earth-fixed rotation.
                # Build once; forward only projects this small coordinate array.
                level = 0
                while 10 * 4**level + 2 < n_latent_tokens:
                    level += 1
                if 10 * 4**level + 2 != n_latent_tokens:
                    raise ValueError("Spherical positions require icosphere tokens")
                self.mesh_rotation = tuple(mesh_rotation)
                mesh, _ = make_rotated_icosphere(
                    level, rotation_degrees=self.mesh_rotation
                )
                self.register_buffer("position_xyz", mesh.xyz.clone(), persistent=False)
                self.position_projection = nn.Linear(3, width)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_channels, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.forcing_mlp = nn.Sequential(
            nn.Linear(n_forcings, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        if denoiser == "dit":
            self.blocks = nn.ModuleList(
                [
                    (
                        FactorizedDiTBlock(
                            width,
                            n_heads,
                            ffn_ratio,
                            residual_film_only=residual_film_only,
                        )
                        if factorized_film
                        else DiTBlock(
                            width,
                            n_heads,
                            ffn_ratio,
                            width,
                            residual_film_only=residual_film_only,
                            gated_branch_film=gated_branch_film,
                        )
                    )
                    for _ in range(depth)
                ]
            )
            # Residual-only mode keeps an unnormalized path to the output.
            # Factorized full-path mode needs no extra affine parameters: its
            # conditioners already supply those, keeping the two sizes matched.
            # Retain the original affine LayerNorm for legacy joint-FiLM models.
            self.output_norm = (
                nn.Identity()
                if residual_film_only
                else nn.LayerNorm(width, elementwise_affine=not factorized_film)
            )
            self.output_proj = nn.Linear(width, latent_channels)
        elif denoiser == "mesh_dit":
            self.mesh_dit = MeshDiT(
                width, depth, n_heads, ffn_ratio, mesh_rotation, mesh_refiners
            )
            self.output_norm = nn.Identity()
            self.output_proj = nn.Linear(width, latent_channels)
        else:
            levels = (
                default_unet_levels(n_latent_tokens)
                if unet_mesh_levels is None
                else tuple(unet_mesh_levels)
            )
            if not levels or n_latent_tokens != 10 * 4 ** levels[0] + 2:
                raise ValueError(
                    "U-Net finest mesh must match the AE latent token count"
                )
            self.unet = SphericalUNet(
                latent_channels=latent_channels,
                history_channels=context_channels,
                width=width,
                condition_width=width,
                mesh_levels=levels,
                mesh_rotation=mesh_rotation,
                blocks_per_level=unet_blocks,
                attention_blocks=small_mesh_attention,
                n_heads=n_heads,
                mlp_ratio=ffn_ratio,
            )
        if self.condition_on_co2 and co2_conditioning == "film" and not factorized_film:
            self.co2_mlp = nn.Sequential(
                nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width)
            )
            # A learned missing-condition embedding, distinct from mean CO2.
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
        if self.denoiser in (
            "frozen_dit",
            "factorized_frozen_dit",
            "factorized_mesh_refiner",
            "low_rank_mlp",
        ):
            co2_condition = (
                self.co2_embedding(co2, co2_keep, z_noisy)
                if self.condition_on_co2
                else None
            )
            return self.network(z_noisy, f, context, t, co2_condition)
        co2_conditioning = getattr(self, "co2_conditioning", "film")
        if self.condition_on_co2 and co2_conditioning == "input":
            co2_features = self.co2_input(co2, co2_keep, z_noisy)
            context = torch.cat(
                (context, co2_features[:, None].expand(-1, self.n_latent_tokens, -1)),
                dim=-1,
            )
        if self.denoiser in ("dit", "mesh_dit"):
            identity = self.token_identity.to(dtype=z_noisy.dtype).unsqueeze(0)
            if getattr(self, "spherical_position", False):
                identity = (
                    identity
                    + self.position_projection(self.position_xyz.to(z_noisy))[None]
                )
            h = self.input_proj(z_noisy) + identity
            context = self.context_proj(context)
            if getattr(self, "context_bypass", False):
                # Histories, coupled target and optional input CO2 can carry
                # their amplitudes directly to the output. Reuse the existing
                # projection; add it once, before position or normalization.
                h = h + context
            context = context + identity
        if getattr(self, "factorized_film", False):
            calendar = self.forcing_mlp(f)
            noise_level = self.time_mlp(self.timestep_embedding(t, z_noisy))
            co2_features = self.co2_input(co2, co2_keep, z_noisy)
            for block in self.blocks:
                h = block(
                    h, context, calendar, noise_level, co2_features, self.static_fields
                )
            return self.output_proj(self.output_norm(h))
        cond = self.time_mlp(self.timestep_embedding(t, z_noisy)) + self.forcing_mlp(f)
        if self.condition_on_co2 and co2_conditioning == "film":
            cond = cond + self.co2_embedding(co2, co2_keep, z_noisy)
        if self.denoiser == "unet":
            return self.unet(z_noisy, context, cond)
        if self.denoiser == "mesh_dit":
            return self.output_proj(self.mesh_dit(h, context, cond))
        for block in self.blocks:
            h = block(h, context, cond)
        return self.output_proj(self.output_norm(h))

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

    def co2_input(self, co2, keep, like):
        """Value plus presence flag, broadcast beside each node's histories.

        Only these two features are dropped. Calendar and latent histories stay
        available, including whatever climate information the histories contain.
        """
        batch = like.shape[0]
        if co2 is None:
            return like.new_zeros(batch, 2)
        if keep is None:
            keep = torch.ones(batch, dtype=torch.bool, device=like.device)
        if keep.shape != (batch,) or keep.dtype != torch.bool:
            raise ValueError("CO2 keep mask must be boolean with shape [batch]")
        present = keep.to(like.device)[:, None]
        value = torch.where(
            present, self.transform_co2(co2, like), like.new_zeros(batch, 1)
        )
        return torch.cat((value, present.to(like)), dim=-1)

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
        """CFG on v predictions: null + scale * (conditional - null).

        Both branches see identical noisy states, calendar, history and timestep.
        Scale 1 makes one conditional call; scale 0 makes one null call.
        """
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        if not self.condition_on_co2:
            if guidance_scale != 1:
                raise ValueError(
                    "CO2 guidance requires a CO2-conditioned diffusion model"
                )
            return self(noisy, calendar, history, t)
        if guidance_scale == 0:
            return self(noisy, calendar, history, t, co2=None)
        if co2 is None:
            raise ValueError("Supply target-month CO2 in ppm for conditional diffusion")
        conditional = self(noisy, calendar, history, t, co2=co2, co2_keep=co2_keep)
        if guidance_scale == 1:
            return conditional
        if co2_keep is not None:
            raise ValueError("Training dropout masks cannot be combined with CFG")
        unconditional = self(noisy, calendar, history, t, co2=None)
        return unconditional + guidance_scale * (conditional - unconditional)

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
        return alpha, sigma

    def timestep_embedding(self, t, like):
        half = (self.time_embedding_channels + 1) // 2
        freq = torch.arange(half, device=like.device, dtype=like.dtype)
        freq = torch.exp(-math.log(10_000.0) * freq / max(half - 1, 1))
        phase = t.to(dtype=like.dtype)[:, None] * freq[None, :]
        return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)[
            :, : self.time_embedding_channels
        ]

    def check_latent(self, z, channels, name):
        if z.shape[-2:] != (self.n_latent_tokens, channels):
            raise AssertionError(f"{name} has incorrect shape")

    def diffuse(self, z, t=None, noise=None):
        t = self.prepare_timestep(t, z.shape[0], z.device)
        noise = torch.randn_like(z) if noise is None else noise
        alpha, sigma = self.schedule(t, z)
        return alpha * z + sigma * noise, alpha * noise - sigma * z, t

    def denoise(
        self,
        calendar,
        history,
        noise,
        *,
        timesteps=TIMESTEPS,
        co2=None,
        co2_keep=None,
        guidance_scale=1.0,
    ):
        """Keep autograd through all denoising steps; callers detach deliberately."""
        if (
            timesteps[0] != self.diffusion_steps - 1
            or timesteps[-1] != 0
            or any(a <= b for a, b in zip(timesteps[:-1], timesteps[1:]))
        ):
            raise ValueError(
                "Descending sampler grid must include both diffusion endpoints"
            )
        grid = torch.tensor(timesteps, device=noise.device)
        z, previous_data, previous_step = noise, None, None
        for i, step in enumerate(grid):
            t = step.expand(z.shape[0])
            v = self.predict_v(
                z,
                calendar,
                history,
                t,
                co2=co2,
                co2_keep=co2_keep,
                guidance_scale=guidance_scale,
            )
            alpha, sigma = self.schedule(t, z)
            data = alpha * z - sigma * v
            if i == len(grid) - 1:
                # Also used by atmosphere-first training: normalize BEFORE this
                # clean atmosphere becomes conditioning for the ocean head.
                return self.sample_normalizer(data)
            z = _advance(
                z,
                data,
                previous_data,
                head=self,
                step=step,
                next_step=grid[i + 1],
                previous_step=previous_step,
                method="dpmpp2m_midpoint",
            )
            previous_data, previous_step = data, step

    @torch.no_grad()
    def sample(
        self,
        calendar,
        history,
        noise,
        *,
        timesteps=TIMESTEPS,
        co2=None,
        guidance_scale=1.0,
    ):
        return self.denoise(
            calendar,
            history,
            noise,
            timesteps=timesteps,
            co2=co2,
            guidance_scale=guidance_scale,
        )


class SphericalDiT(LatentDiffusion):
    """The original full-attention denoiser, with its unchanged checkpoint layout."""

    def __init__(self, **options):
        super().__init__(denoiser="dit", **options)


class SphericalTransformer(nn.Module):
    """Atomic full-attention stack on spherical tokens, without a noise schedule.

    Inputs are already embedded [batch,node,width] tensors and a [batch,width]
    conditioning vector. SphericalDiT uses the same DiTBlock building block.
    """

    def __init__(self, width, depth=4, n_heads=4, ffn_ratio=1.55):
        super().__init__()
        self.blocks = nn.ModuleList(
            DiTBlock(width, n_heads, ffn_ratio, width) for _ in range(depth)
        )

    def forward(self, tokens, context, condition):
        for block in self.blocks:
            tokens = block(tokens, context, condition)
        return tokens


class Coupling(str, Enum):
    JACOBI = "jacobi"  # contemporaneous noisy latents, synchronous denoising
    ATMOSPHERE_FIRST = "atmosphere_first"  # generated clean atmosphere -> ocean


def ar1_noise(like, previous=None, *, tau_months, innovation=None):
    """Stationary unit-variance AR(1); tau=0 is independent white noise."""
    if tau_months < 0:
        raise ValueError("Noise timescale cannot be negative")
    innovation = torch.randn_like(like) if innovation is None else innovation
    if previous is None:
        return innovation
    alpha = math.exp(-1.0 / tau_months) if tau_months else 0.0
    return alpha * previous + math.sqrt(1 - alpha**2) * innovation


class CO2Predictor(nn.Module):
    """Deterministic monthly CO2 update, outside the diffusion/noise process.

    Carry log(CO2 / 280) forward and predict its increment. Normalization is
    fitted on training months only. Climate summaries are detached: this head
    learns to predict measured CO2, not to reshape the climate latent space.
    """

    def __init__(
        self, channels, width, log_mean, log_std, increment_mean, increment_std
    ):
        super().__init__()
        values = (log_mean, log_std, increment_mean, increment_std)
        if (
            not all(math.isfinite(v) for v in values)
            or min(log_std, increment_std) <= 0
        ):
            raise ValueError("CO2 normalization must be finite, with positive scales")
        if width < 1:
            raise ValueError("CO2 head width must be positive")
        self.width = width
        self.log_mean, self.log_std = float(log_mean), float(log_std)
        self.increment_mean, self.increment_std = float(increment_mean), float(
            increment_std
        )
        # Two CO2 features, six calendar features, and two months of each latent.
        self.mlp = nn.Sequential(
            nn.Linear(2 + 6 + 2 * channels, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        # Start with the observed mean monthly growth, not a random ppm jump.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, history, atmosphere_history, ocean_history, calendar):
        """Return next-month ppm; CO2 history is [previous, current], shape B x 2."""
        if history.shape != (calendar.shape[0], 2):
            raise ValueError(
                "CO2 history must have shape (batch, 2): previous, current"
            )
        if not torch.isfinite(history).all() or (history <= 0).any():
            raise ValueError("CO2 history must be positive and finite")
        q = torch.log(history / 280.0)
        current = (q[:, 1] - self.log_mean) / self.log_std
        growth = (q[:, 1] - q[:, 0] - self.increment_mean) / self.increment_std
        features = torch.cat(
            (
                current[:, None],
                growth[:, None],
                calendar,
                atmosphere_history.detach().mean(dim=1),
                ocean_history.detach().mean(dim=1),
            ),
            dim=-1,
        )
        increment = self.increment_mean + self.increment_std * self.mlp(
            features
        ).squeeze(-1)
        prediction = history[:, 1] * torch.exp(increment)
        if not torch.isfinite(prediction).all() or (prediction <= 0).any():
            raise FloatingPointError("CO2 prediction is nonfinite or nonpositive")
        return prediction


class CoupledLatentDiffusion(nn.Module):
    def __init__(
        self,
        *,
        atmosphere_latent_channels=4,
        ocean_latent_channels=4,
        n_latent_tokens=162,
        width=132,
        depth=4,
        n_heads=4,
        ffn_ratio=1.55,
        time_embedding_channels=64,
        atmosphere_tau=0.5,
        ocean_tau=6.0,
        coupling="jacobi",
        cross_gradients=False,
        condition_on_co2=False,
        co2_conditioning="film",
        co2_dropout=0.0,
        co2_mean=0.0,
        co2_std=1.0,
        co2_transform="standardized",
        co2_reference_ppm=280.0,
        prognostic_co2=False,
        predict_increments=False,
        co2_background=False,
        learn_co2_background=True,
        atmosphere_increment_mean=None,
        atmosphere_increment_std=None,
        ocean_increment_mean=None,
        ocean_increment_std=None,
        co2_head_width=32,
        co2_log_mean=0.0,
        co2_log_std=1.0,
        co2_increment_mean=0.0,
        co2_increment_std=1.0,
        denoiser="dit",
        mesh_refiners=0,
        unet_mesh_levels=None,
        mesh_rotation=(17.0, 23.0, 11.0),
        unet_blocks=2,
        small_mesh_attention=1,
        sampler_timesteps=None,
        normalize_latent_samples=False,
        residual_film_only=False,
        context_bypass=False,
        gated_branch_film=False,
        spherical_position=False,
        factorized_film=False,
        static_fields=None,
        calendar_width=256,
        mesh_hops=3,
        noise_width=None,
        co2_width=None,
    ):
        super().__init__()
        if denoiser != "low_rank_mlp" and (
            noise_width is not None or co2_width is not None
        ):
            raise ValueError("Separate noise_width/co2_width are currently MLP options")
        self.factorized_film = bool(factorized_film)
        self.denoiser = denoiser
        self.residual_film_only = bool(residual_film_only)
        self.context_bypass = bool(context_bypass)
        self.gated_branch_film = bool(gated_branch_film)
        self.spherical_position = bool(spherical_position)
        self.normalize_latent_samples = bool(normalize_latent_samples)
        self.coupling = Coupling(coupling)
        self.predict_increments = bool(predict_increments)
        self.co2_background = bool(co2_background)
        self.learn_co2_background = bool(learn_co2_background)
        if self.co2_background:
            from .co2_background import CO2Background

            if (
                predict_increments
                or prognostic_co2
                or condition_on_co2
                or normalize_latent_samples
                or self.coupling != Coupling.JACOBI
            ):
                raise ValueError(
                    "CO2 background requires Jacobi state diffusion without extra "
                    "CO2 conditioning, increments, or spatial normalization"
                )
            self.atmosphere_background = CO2Background(
                n_latent_tokens, atmosphere_latent_channels, learn=learn_co2_background
            )
            self.ocean_background = CO2Background(
                n_latent_tokens, ocean_latent_channels, learn=learn_co2_background
            )
        if self.predict_increments:
            if self.coupling != Coupling.JACOBI:
                raise ValueError(
                    "Increment prediction currently requires Jacobi coupling"
                )
            if self.normalize_latent_samples:
                raise ValueError("Do not spatially normalize sampled increments")
            # Fixed, training-only scalar pairs in the existing normalized AE
            # coordinates. These are not learned relaxation coefficients.
            for component, mean, std in (
                ("atmosphere", atmosphere_increment_mean, atmosphere_increment_std),
                ("ocean", ocean_increment_mean, ocean_increment_std),
            ):
                if (
                    mean is None
                    or std is None
                    or not math.isfinite(mean)
                    or not math.isfinite(std)
                    or std <= 0
                ):
                    raise ValueError(
                        f"Supply a finite fitted {component} increment mean and positive std"
                    )
                setattr(self, f"{component}_increment_mean", float(mean))
                setattr(self, f"{component}_increment_std", float(std))
        self.cross_gradients = cross_gradients
        self.condition_on_co2 = bool(condition_on_co2)
        self.co2_conditioning = co2_conditioning
        self.prognostic_co2 = bool(prognostic_co2)
        if self.prognostic_co2 and not self.condition_on_co2:
            raise ValueError("Prognostic CO2 requires a CO2-conditioned denoiser")
        self.co2_dropout = float(co2_dropout)
        if not 0 <= self.co2_dropout < 1:
            raise ValueError("co2_dropout must be in [0, 1)")
        if self.co2_dropout and not self.condition_on_co2:
            raise ValueError("CO2 dropout requires CO2 conditioning")
        self.ffn_ratio = ffn_ratio
        self.atmosphere_latent_channels = atmosphere_latent_channels
        self.ocean_latent_channels = ocean_latent_channels
        self.atmosphere_tau, self.ocean_tau = atmosphere_tau, ocean_tau
        a, o = atmosphere_latent_channels, ocean_latent_channels
        self.atmosphere = LatentDiffusion(
            latent_channels=a,
            condition_channels=2 * a
            + 2 * o
            + (o if self.coupling == Coupling.JACOBI else 0),
            n_latent_tokens=n_latent_tokens,
            width=width,
            depth=depth,
            n_heads=n_heads,
            ffn_ratio=ffn_ratio,
            time_embedding_channels=time_embedding_channels,
            condition_on_co2=condition_on_co2,
            co2_conditioning=co2_conditioning,
            co2_mean=co2_mean,
            co2_std=co2_std,
            co2_transform=co2_transform,
            co2_reference_ppm=co2_reference_ppm,
            denoiser=denoiser,
            mesh_refiners=mesh_refiners,
            unet_mesh_levels=unet_mesh_levels,
            mesh_rotation=mesh_rotation,
            unet_blocks=unet_blocks,
            small_mesh_attention=small_mesh_attention,
            normalize_latent_samples=normalize_latent_samples,
            residual_film_only=residual_film_only,
            context_bypass=context_bypass,
            gated_branch_film=gated_branch_film,
            spherical_position=spherical_position,
            factorized_film=factorized_film,
            static_fields=static_fields,
            calendar_width=calendar_width,
            mesh_hops=mesh_hops,
            noise_width=noise_width,
            co2_width=co2_width,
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
            condition_on_co2=condition_on_co2,
            co2_conditioning=co2_conditioning,
            co2_mean=co2_mean,
            co2_std=co2_std,
            co2_transform=co2_transform,
            co2_reference_ppm=co2_reference_ppm,
            denoiser=denoiser,
            mesh_refiners=mesh_refiners,
            unet_mesh_levels=unet_mesh_levels,
            mesh_rotation=mesh_rotation,
            unet_blocks=unet_blocks,
            small_mesh_attention=small_mesh_attention,
            normalize_latent_samples=normalize_latent_samples,
            residual_film_only=residual_film_only,
            context_bypass=context_bypass,
            gated_branch_film=gated_branch_film,
            spherical_position=spherical_position,
            factorized_film=factorized_film,
            static_fields=static_fields,
            calendar_width=calendar_width,
            mesh_hops=mesh_hops,
            noise_width=noise_width,
            co2_width=co2_width,
        )
        self.n_latent_tokens = n_latent_tokens
        self.diffusion_steps = self.atmosphere.diffusion_steps
        self.sampler_timesteps = tuple(
            TIMESTEPS if sampler_timesteps is None else sampler_timesteps
        )
        if (
            len(self.sampler_timesteps) < 2
            or any(type(step) is not int for step in self.sampler_timesteps)
            or self.sampler_timesteps[0] != self.diffusion_steps - 1
            or self.sampler_timesteps[-1] != 0
            or any(
                a <= b
                for a, b in zip(self.sampler_timesteps[:-1], self.sampler_timesteps[1:])
            )
        ):
            raise ValueError(
                "sampler_timesteps must be descending integers including both endpoints"
            )
        if self.prognostic_co2:
            self.co2_predictor = CO2Predictor(
                a + o,
                co2_head_width,
                co2_log_mean,
                co2_log_std,
                co2_increment_mean,
                co2_increment_std,
            )

    def diffusion_targets(self, atmosphere, ocean, atmosphere_history, ocean_history):
        """Map next states to the quantities noised/scored by the two heads.

        Histories always contain full states, ordered current then previous.
        With increment prediction, both heads and their noisy coupled targets
        use standardized increments throughout training and reverse diffusion.
        """
        if not getattr(self, "predict_increments", False):
            return atmosphere, ocean
        a_current = atmosphere_history[..., : self.atmosphere_latent_channels]
        o_current = ocean_history[..., : self.ocean_latent_channels]
        return (
            (atmosphere - a_current - self.atmosphere_increment_mean)
            / self.atmosphere_increment_std,
            (ocean - o_current - self.ocean_increment_mean) / self.ocean_increment_std,
        )

    def restore_next_states(self, atmosphere, ocean, atmosphere_history, ocean_history):
        """Invert increment scaling and add the current state exactly once.

        The sampled increment includes any learned drift, damping and noise.
        No additional persistence/relaxation factor is applied to the state.
        Public samplers return full states, ready for decoding or the next history.
        """
        if not getattr(self, "predict_increments", False):
            return atmosphere, ocean
        return (
            atmosphere_history[..., : self.atmosphere_latent_channels]
            + self.atmosphere_increment_mean
            + self.atmosphere_increment_std * atmosphere,
            ocean_history[..., : self.ocean_latent_channels]
            + self.ocean_increment_mean
            + self.ocean_increment_std * ocean,
        )

    def predict_co2(self, history, atmosphere_history, ocean_history, calendar):
        """Advance the deterministic part of the joint climate/CO2 state."""
        if not self.prognostic_co2:
            raise ValueError("This transition has no prognostic CO2 head")
        return self.co2_predictor(history, atmosphere_history, ocean_history, calendar)

    def co2_keep_mask(self, batch_size, device):
        """One dropout decision per sequence, shared by both heads and all steps."""
        if not self.condition_on_co2:
            return None
        if self.training and self.co2_dropout:
            return torch.rand(batch_size, device=device) >= self.co2_dropout
        return torch.ones(batch_size, device=device, dtype=torch.bool)

    def _atmosphere_context(self, atmosphere_history, ocean_history, noisy_ocean=None):
        if not self.cross_gradients:
            ocean_history = ocean_history.detach()
            noisy_ocean = None if noisy_ocean is None else noisy_ocean.detach()
        values = (
            (atmosphere_history, ocean_history, noisy_ocean)
            if self.coupling == Coupling.JACOBI
            else (atmosphere_history, ocean_history)
        )
        return torch.cat(values, -1)

    def _ocean_context(self, ocean_history, atmosphere_history, atmosphere):
        if not self.cross_gradients:
            atmosphere_history, atmosphere = (
                atmosphere_history.detach(),
                atmosphere.detach(),
            )
        return torch.cat((ocean_history, atmosphere_history, atmosphere), -1)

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
        return atmosphere, ocean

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
        co2_history=None,
    ):
        """Generate full next-month AE latents, with gradients through the solver.

        With a CO2 background, inputs/outputs remain in saved AE coordinates;
        only the denoisers and their noisy candidates use residual coordinates.
        History forcing is chronological (previous, current).
        """
        if self.co2_background:
            atmosphere_history = self.atmosphere_background.history_residual(
                atmosphere_history, co2_history
            )
            ocean_history = self.ocean_background.history_residual(
                ocean_history, co2_history
            )
            if co2 is None:
                raise ValueError("Supply target-month CO2 to restore the background")
        atmosphere_noise, ocean_noise = (
            self.terminal_noise(atmosphere_history, ocean_history, previous_noise)
            if noise is None
            else noise
        )
        if self.coupling == Coupling.JACOBI:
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
                **({"residual_coordinates": True} if self.co2_background else {}),
            )
        else:
            atmosphere = self.atmosphere.denoise(
                calendar,
                self._atmosphere_context(atmosphere_history, ocean_history),
                atmosphere_noise,
                timesteps=self.sampler_timesteps,
                co2=co2,
                co2_keep=co2_keep,
                guidance_scale=guidance_scale,
            )
            ocean = self.ocean.denoise(
                calendar,
                self._ocean_context(ocean_history, atmosphere_history, atmosphere),
                ocean_noise,
                timesteps=self.sampler_timesteps,
                co2=co2,
                co2_keep=co2_keep,
                guidance_scale=guidance_scale,
            )
        if self.co2_background:
            atmosphere = self.atmosphere_background.restore(atmosphere, co2)
            ocean = self.ocean_background.restore(ocean, co2)
        return atmosphere, ocean, atmosphere_noise, ocean_noise

    @torch.no_grad()
    def sample(
        self,
        calendar,
        atmosphere_history,
        ocean_history,
        *,
        previous_noise=(None, None),
        noise=None,
        co2=None,
        guidance_scale=1.0,
        co2_history=None,
    ):
        return self.denoise(
            calendar,
            atmosphere_history,
            ocean_history,
            previous_noise=previous_noise,
            noise=noise,
            co2=co2,
            guidance_scale=guidance_scale,
            co2_history=co2_history,
        )


SamplerMethod = Literal["ddim", "dpmpp2m_midpoint", "dpmpp2m_heun"]
TimestepSpacing = Literal["t", "theta", "logsnr"]


def _warped_progress(nfe: int, rho: float, *, device: torch.device) -> torch.Tensor:
    if nfe < 2:
        raise ValueError("nfe must be at least two")
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError("rho must be positive and finite")
    return torch.linspace(0.0, 1.0, nfe, device=device, dtype=torch.float64).pow(rho)


def make_timesteps(
    alpha: torch.Tensor,
    sigma: torch.Tensor,
    *,
    nfe: int,
    spacing: TimestepSpacing = "t",
    rho: float = 1.0,
) -> torch.Tensor:
    """Return a strictly descending grid from the noisiest to cleanest index.

    ``rho`` warps progress from the noisiest endpoint. Values above one devote
    more evaluations to the high-noise end; values below one devote more to
    the low-noise end. The returned grid always contains both endpoint indices.
    """

    if alpha.ndim != 1 or sigma.ndim != 1 or alpha.shape != sigma.shape:
        raise ValueError("alpha and sigma must be same-length one-dimensional tensors")
    if nfe > alpha.numel():
        raise ValueError("nfe cannot exceed the number of diffusion timesteps")
    # Timestep selection is discrete and outside the learned computation. Do
    # its higher-precision arithmetic on CPU: MPS intentionally has no float64
    # tensor support, and casting before transferring would fail there.
    target_device = alpha.device
    cpu = torch.device("cpu")
    progress = _warped_progress(nfe, rho, device=cpu)
    alpha64 = alpha.detach().cpu().to(dtype=torch.float64)
    sigma64 = sigma.detach().cpu().to(dtype=torch.float64)
    if spacing == "t":
        # Match the prototypes' existing linspace(...).round() definition
        # exactly, including PyTorch's half-to-even behavior.
        steps = ((alpha.numel() - 1) * (1.0 - progress)).round().to(dtype=torch.long)
        steps[0] = alpha.numel() - 1
        steps[-1] = 0
        if not bool(torch.all(steps[:-1] > steps[1:])):
            raise ValueError(
                f"{spacing} spacing with nfe={nfe} and rho={rho:g} produced duplicate "
                "or non-descending timesteps"
            )
        return steps.to(device=target_device)
    if spacing == "theta":
        coordinate = torch.atan2(sigma64, alpha64)
    elif spacing == "logsnr":
        coordinate = torch.log(alpha64.clamp_min(1.0e-30)) - torch.log(
            sigma64.clamp_min(1.0e-30)
        )
    else:
        raise ValueError(f"Unknown timestep spacing: {spacing!r}")

    target = coordinate[-1] + progress * (coordinate[0] - coordinate[-1])
    distance = (coordinate[:, None] - target[None, :]).abs()
    steps = distance.argmin(dim=0).to(dtype=torch.long)
    steps[0] = alpha.numel() - 1
    steps[-1] = 0
    if not bool(torch.all(steps[:-1] > steps[1:])):
        raise ValueError(
            f"{spacing} spacing with nfe={nfe} and rho={rho:g} produced duplicate "
            "or non-descending timesteps"
        )
    return steps.to(device=target_device)


def _schedule_value(
    head, step: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    timestep = step.expand(like.shape[0])
    return head.schedule(timestep, like)


def _lambda(alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    tiny = torch.finfo(alpha.dtype).tiny
    return torch.log(alpha.clamp_min(tiny)) - torch.log(sigma.clamp_min(tiny))


def _first_order_update(
    sample: torch.Tensor,
    data_prediction: torch.Tensor,
    *,
    alpha: torch.Tensor,
    sigma: torch.Tensor,
    alpha_next: torch.Tensor,
    sigma_next: torch.Tensor,
) -> torch.Tensor:
    noise_prediction = (sample - alpha * data_prediction) / sigma.clamp_min(
        torch.finfo(sample.dtype).tiny
    )
    return alpha_next * data_prediction + sigma_next * noise_prediction


def _dpmpp2m_update(
    sample: torch.Tensor,
    data_prediction: torch.Tensor,
    previous_data_prediction: torch.Tensor | None,
    *,
    alpha: torch.Tensor,
    sigma: torch.Tensor,
    alpha_next: torch.Tensor,
    sigma_next: torch.Tensor,
    previous_alpha: torch.Tensor | None,
    previous_sigma: torch.Tensor | None,
    solver_type: Literal["midpoint", "heun"],
) -> torch.Tensor:
    """Apply one DPM-Solver++(2M) data-prediction update."""

    if previous_data_prediction is None:
        return _first_order_update(
            sample,
            data_prediction,
            alpha=alpha,
            sigma=sigma,
            alpha_next=alpha_next,
            sigma_next=sigma_next,
        )
    if previous_alpha is None or previous_sigma is None:
        raise ValueError("the previous schedule values are required for a 2M update")
    lambda_current = _lambda(alpha, sigma)
    lambda_next = _lambda(alpha_next, sigma_next)
    lambda_previous = _lambda(previous_alpha, previous_sigma)
    h = lambda_next - lambda_current
    h_previous = lambda_current - lambda_previous
    ratio = h_previous / h
    first_difference = (data_prediction - previous_data_prediction) / ratio
    expm1_negative_h = torch.expm1(-h)
    updated = (
        sigma_next / sigma
    ) * sample - alpha_next * expm1_negative_h * data_prediction
    if solver_type == "midpoint":
        return updated - 0.5 * alpha_next * expm1_negative_h * first_difference
    if solver_type == "heun":
        return updated + alpha_next * (expm1_negative_h / h + 1.0) * first_difference
    raise ValueError(f"Unknown DPM-Solver++ solver type: {solver_type!r}")


def _advance(
    sample: torch.Tensor,
    data_prediction: torch.Tensor,
    previous_data_prediction: torch.Tensor | None,
    *,
    head,
    step: torch.Tensor,
    next_step: torch.Tensor,
    previous_step: torch.Tensor | None,
    method: SamplerMethod,
) -> torch.Tensor:
    alpha, sigma = _schedule_value(head, step, sample)
    alpha_next, sigma_next = _schedule_value(head, next_step, sample)
    if method == "ddim":
        return _first_order_update(
            sample,
            data_prediction,
            alpha=alpha,
            sigma=sigma,
            alpha_next=alpha_next,
            sigma_next=sigma_next,
        )
    previous_alpha = previous_sigma = None
    if previous_step is not None:
        previous_alpha, previous_sigma = _schedule_value(head, previous_step, sample)
    return _dpmpp2m_update(
        sample,
        data_prediction,
        previous_data_prediction,
        alpha=alpha,
        sigma=sigma,
        alpha_next=alpha_next,
        sigma_next=sigma_next,
        previous_alpha=previous_alpha,
        previous_sigma=previous_sigma,
        solver_type="midpoint" if method == "dpmpp2m_midpoint" else "heun",
    )


def denoise_paired_with_timesteps(
    transition,
    forcings: torch.Tensor,
    atmosphere_history: torch.Tensor,
    ocean_history: torch.Tensor,
    *,
    timesteps: torch.Tensor,
    method: SamplerMethod,
    atmosphere_noise: torch.Tensor,
    ocean_noise: torch.Tensor,
    co2=None,
    co2_keep=None,
    guidance_scale=1.0,
    residual_coordinates=False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denoise paired heads and return full next states, including for increments.

    MDV1 rebuilds each head's context at every reverse-time step, so an
    atmospheric score sees the current ocean noisy state and vice versa.
    Terminal-noise construction remains outside this helper and the two AR(1)
    innovations are still independent.
    For additive-background models this low-level solver takes/returns residual
    coordinates. Use transition.sample/denoise for original AE coordinates.
    """

    if getattr(transition, "co2_background", False) and not residual_coordinates:
        raise ValueError(
            "CO2-background sampling requires residual coordinates here; "
            "use transition.sample with target and history CO2 for full AE states"
        )

    if timesteps.ndim != 1 or timesteps.numel() < 2:
        raise ValueError(
            "timesteps must be a one-dimensional grid with at least two entries"
        )
    if not bool(torch.all(timesteps[:-1] > timesteps[1:])):
        raise ValueError("timesteps must be strictly descending")
    if int(timesteps[0]) != transition.diffusion_steps - 1 or int(timesteps[-1]) != 0:
        raise ValueError("timesteps must include both diffusion endpoints")
    if method not in {"ddim", "dpmpp2m_midpoint", "dpmpp2m_heun"}:
        raise ValueError(f"Unknown sampler method: {method!r}")

    batch_size = atmosphere_history.shape[0]
    expected_atmosphere_shape = (
        batch_size,
        transition.n_latent_tokens,
        transition.atmosphere_latent_channels,
    )
    expected_ocean_shape = (
        batch_size,
        transition.n_latent_tokens,
        transition.ocean_latent_channels,
    )
    if atmosphere_noise.shape != expected_atmosphere_shape:
        raise ValueError(
            "atmosphere terminal noise has shape "
            f"{tuple(atmosphere_noise.shape)}, expected {expected_atmosphere_shape}"
        )
    if ocean_noise.shape != expected_ocean_shape:
        raise ValueError(
            "ocean terminal noise has shape "
            f"{tuple(ocean_noise.shape)}, expected {expected_ocean_shape}"
        )

    atmosphere, ocean = atmosphere_noise, ocean_noise
    timesteps = timesteps.to(device=atmosphere.device)
    previous_atmosphere_data = previous_ocean_data = None
    previous_step = None

    for index, step in enumerate(timesteps):
        timestep = step.expand(batch_size)
        atmosphere_v = transition.atmosphere.predict_v(
            atmosphere,
            forcings,
            transition._atmosphere_context(atmosphere_history, ocean_history, ocean),
            timestep,
            co2=co2,
            co2_keep=co2_keep,
            guidance_scale=guidance_scale,
        )
        ocean_v = transition.ocean.predict_v(
            ocean,
            forcings,
            transition._ocean_context(ocean_history, atmosphere_history, atmosphere),
            timestep,
            co2=co2,
            co2_keep=co2_keep,
            guidance_scale=guidance_scale,
        )
        atmosphere_alpha, atmosphere_sigma = transition.atmosphere.schedule(
            timestep, atmosphere
        )
        ocean_alpha, ocean_sigma = transition.ocean.schedule(timestep, ocean)
        atmosphere_data = (
            atmosphere_alpha * atmosphere - atmosphere_sigma * atmosphere_v
        )
        ocean_data = ocean_alpha * ocean - ocean_sigma * ocean_v
        if index == timesteps.numel() - 1:
            # The same clean-sample projection is used by differentiable
            # training histories, normal forecasts, and diagnostic samplers.
            # Never project v predictions, terminal noise, or intermediate x_t.
            result = (
                transition.atmosphere.sample_normalizer(atmosphere_data),
                transition.ocean.sample_normalizer(ocean_data),
            )
            if getattr(transition, "predict_increments", False):
                return transition.restore_next_states(
                    *result, atmosphere_history, ocean_history
                )
            return result
        next_step = timesteps[index + 1]
        atmosphere = _advance(
            atmosphere,
            atmosphere_data,
            previous_atmosphere_data,
            head=transition.atmosphere,
            step=step,
            next_step=next_step,
            previous_step=previous_step,
            method=method,
        )
        ocean = _advance(
            ocean,
            ocean_data,
            previous_ocean_data,
            head=transition.ocean,
            step=step,
            next_step=next_step,
            previous_step=previous_step,
            method=method,
        )
        previous_atmosphere_data = atmosphere_data
        previous_ocean_data = ocean_data
        previous_step = step
    raise AssertionError("unreachable sampler exit")
