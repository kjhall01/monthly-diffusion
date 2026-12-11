"""Spherical beta-VAEs and coupled monthly latent diffusion."""

from .autoencoder import Autoencoder, Encoder, Decoder
from .diffusion import (
    FrozenDiT,
    FrozenDiTBlock,
    LatentDiffusion,
    CoupledLatentDiffusion,
)
from .preprocessing import Preprocessor, Variable, LatentNormalizer, select_variables
from .model import ClimateModel
from .rollout import Forecast
from .loading import (
    load_autoencoder,
    load_diffusion,
    load_models,
    save_model,
    load_model,
    decode_chunk,
)

__version__ = "1.0.0.dev0"

__all__ = [
    "Autoencoder",
    "Encoder",
    "Decoder",
    "FrozenDiT",
    "FrozenDiTBlock",
    "LatentDiffusion",
    "CoupledLatentDiffusion",
    "Preprocessor",
    "Variable",
    "LatentNormalizer",
    "select_variables",
    "ClimateModel",
    "Forecast",
    "load_autoencoder",
    "load_diffusion",
    "load_models",
    "save_model",
    "load_model",
    "decode_chunk",
]
