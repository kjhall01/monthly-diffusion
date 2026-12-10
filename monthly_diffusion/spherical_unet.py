"""A mesh U-Net for diffusion: local residual blocks and optional coarse attention.

Inputs and outputs are [batch, node, channel]. History stays spatial throughout
the hierarchy. The diffusion wrapper supplies one embedding of noise level,
calendar, and optional CO2. FiLM acts only inside residual updates.
"""

import math
import torch
from torch import nn

from .autoencoder import MeanPool
from .ecc import PaddedECC
from .mesh import (
    make_rotated_icosphere,
    build_mesh_adjacency_map,
    build_radius_map,
    build_barycentric_map,
    MESH_ROTATION_DEGREES,
)


def default_unet_levels(n_tokens):
    """Infer an icosphere's level, then coarsen to M1 (or keep M0 alone)."""
    level = 0
    while 10 * 4**level + 2 < n_tokens:
        level += 1
    if 10 * 4**level + 2 != n_tokens:
        raise ValueError(
            "U-Net latents must use an icosphere: 12, 42, 162, 642, ... nodes"
        )
    return tuple(range(level, min(1, level) - 1, -1))


class ConditionedNorm(nn.Module):
    """Normalize an update branch and apply global FiLM conditioning."""

    def __init__(self, width, condition_width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.affine = nn.Linear(condition_width, 2 * width)
        nn.init.normal_(self.affine.weight, std=1e-3)
        nn.init.zeros_(self.affine.bias)

    def forward(self, features, condition):
        scale, shift = self.affine(condition).chunk(2, -1)
        return self.norm(features) * (1 + scale[:, None]) + shift[:, None]


class MeshResidualBlock(nn.Module):
    """Mix adjacent mesh nodes, then mix channels; keep a raw residual path."""

    def __init__(self, width, edge_channels, condition_width, mlp_ratio):
        super().__init__()
        self.spatial_norm = ConditionedNorm(width, condition_width)
        self.spatial = PaddedECC(
            width, width, edge_channels, width, residual=False, aggregation="mean"
        )
        self.channel_norm = ConditionedNorm(width, condition_width)
        hidden = max(1, round(width * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width)
        )

    def forward(self, features, condition, mapping):
        update = self.spatial_norm(features, condition)
        features = features + self.spatial(update, None, mapping)
        return features + self.mlp(self.channel_norm(features, condition))


class SmallMeshAttention(nn.Module):
    """Global self-attention only on the smallest mesh, plus a residual MLP."""

    def __init__(self, width, condition_width, n_heads, mlp_ratio):
        super().__init__()
        self.attention_norm = ConditionedNorm(width, condition_width)
        self.attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.channel_norm = ConditionedNorm(width, condition_width)
        hidden = max(1, round(width * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width)
        )

    def forward(self, features, condition):
        update = self.attention_norm(features, condition)
        update, _ = self.attention(update, update, update, need_weights=False)
        features = features + update
        return features + self.mlp(self.channel_norm(features, condition))


class SphericalUNet(nn.Module):
    """M3 -> M2 -> M1 -> M2 -> M3 by default; zero attention blocks is supported.

    Meshes use the AE's vertex ordering and rotation. No ocean mask is applied
    here: AE latents are dense mesh fields even where physical fields are masked.
    Width is constant across levels to keep the architecture easy to modify.
    """

    def __init__(
        self,
        *,
        latent_channels=4,
        history_channels=20,
        width=128,
        condition_width=128,
        mesh_levels=(3, 2, 1),
        mesh_rotation=MESH_ROTATION_DEGREES,
        blocks_per_level=2,
        attention_blocks=1,
        n_heads=4,
        mlp_ratio=2.0,
    ):
        super().__init__()
        if not mesh_levels or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in mesh_levels
        ):
            raise ValueError("mesh_levels must contain nonnegative integers")
        if any(a <= b for a, b in zip(mesh_levels, mesh_levels[1:])):
            raise ValueError("mesh_levels must run finest to coarsest")
        if not isinstance(blocks_per_level, int) or blocks_per_level < 1:
            raise ValueError("blocks_per_level must be a positive integer")
        if not isinstance(attention_blocks, int) or attention_blocks < 0:
            raise ValueError("attention_blocks must be a nonnegative integer")
        if min(width, condition_width, latent_channels) < 1 or history_channels < 0:
            raise ValueError(
                "Require positive feature widths and nonnegative history channels"
            )
        if not math.isfinite(mlp_ratio) or mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive and finite")
        if attention_blocks and (n_heads < 1 or width % n_heads):
            raise ValueError("Attention requires width divisible by positive n_heads")
        self.mesh_levels = tuple(mesh_levels)
        self.mesh_rotation = tuple(mesh_rotation)
        self.blocks_per_level = blocks_per_level
        self.attention_blocks = attention_blocks
        self.latent_channels, self.history_channels = latent_channels, history_channels
        self.condition_width = condition_width
        self.n_latent_tokens = 10 * 4 ** self.mesh_levels[0] + 2

        # Build fixed geometry once. ECC caches its device-specific edge tables.
        pairs = [
            make_rotated_icosphere(level, rotation_degrees=mesh_rotation)
            for level in mesh_levels
        ]
        self.meshes = [mesh for mesh, _ in pairs]
        self.neighbors = [
            build_mesh_adjacency_map(mesh, faces, bidirectional=True)
            for mesh, faces in pairs
        ]
        self.down_maps, self.up_maps = [], []
        for (fine, _), (coarse, faces) in zip(pairs, pairs[1:]):
            self.down_maps.append(
                build_radius_map(
                    fine,
                    coarse,
                    radius_meters="auto",
                    auto_radius_graph="target",
                    name=f"{fine.name}_to_{coarse.name}",
                )
            )
            self.up_maps.append(build_barycentric_map(coarse, faces, fine))
        self.register_buffer("xyz", self.meshes[0].xyz.clone(), persistent=False)
        self.input_projection = nn.Linear(latent_channels, width)
        self.history_projection = nn.Linear(history_channels, width)
        self.position_projection = nn.Linear(3, width)
        self.history_pools = nn.ModuleList(
            MeanPool(mapping) for mapping in self.down_maps
        )
        self.down = nn.ModuleList(
            PaddedECC(
                width,
                width,
                mapping.edge_set.edge_attr_dim,
                width,
                residual=False,
                aggregation="mean",
            )
            for mapping in self.down_maps
        )
        self.up = nn.ModuleList(
            PaddedECC(
                width,
                width,
                mapping.edge_set.edge_attr_dim,
                width,
                residual=False,
                aggregation="mean",
            )
            for mapping in self.up_maps
        )
        self.encoder_blocks = nn.ModuleList(
            nn.ModuleList(
                MeshResidualBlock(
                    width, mapping.edge_set.edge_attr_dim, condition_width, mlp_ratio
                )
                for _ in range(blocks_per_level)
            )
            for mapping in self.neighbors
        )
        self.decoder_blocks = nn.ModuleList(
            nn.ModuleList(
                MeshResidualBlock(
                    width, mapping.edge_set.edge_attr_dim, condition_width, mlp_ratio
                )
                for _ in range(blocks_per_level)
            )
            for mapping in self.neighbors[:-1]
        )
        self.skip_projection = nn.ModuleList(
            nn.Linear(2 * width, width) for _ in self.up_maps
        )
        self.attention = nn.ModuleList(
            SmallMeshAttention(width, condition_width, n_heads, mlp_ratio)
            for _ in range(attention_blocks)
        )
        self.output_projection = nn.Linear(width, latent_channels)

    def forward(self, noisy, history, condition):
        if noisy.ndim != 3 or noisy.shape[1:] != (
            self.n_latent_tokens,
            self.latent_channels,
        ):
            raise ValueError("Noisy latent shape differs from the U-Net mesh/channels")
        if history.shape != (
            noisy.shape[0],
            self.n_latent_tokens,
            self.history_channels,
        ):
            raise ValueError("History shape differs from the U-Net mesh/channels")
        if condition.shape != (noisy.shape[0], self.condition_width):
            raise ValueError("Supply one conditioning vector per batch item")
        position = self.position_projection(self.xyz.to(noisy))[None]
        features = self.input_projection(noisy) + position
        histories = [self.history_projection(history) + position]
        for pool in self.history_pools:
            histories.append(pool(histories[-1]))

        skips = []
        for level, blocks in enumerate(self.encoder_blocks):
            features = features + histories[level]
            for block in blocks:
                features = block(features, condition, self.neighbors[level])
            if level < len(self.down):
                skips.append(features)
                features = self.down[level](features, None, self.down_maps[level])
        for block in self.attention:
            features = block(features, condition)
        for level in reversed(range(len(self.up))):
            features = self.up[level](features, None, self.up_maps[level])
            features = self.skip_projection[level](
                torch.cat((features, skips[level]), -1)
            )
            features = features + histories[level]
            for block in self.decoder_blocks[level]:
                features = block(features, condition, self.neighbors[level])
        return self.output_projection(features)
