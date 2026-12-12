"""Aether AI - a from-scratch language model framework.

The package has no dependency on pretrained weights or cloud services.
All models start from random initialization.
"""

__version__ = "0.1.0"

from .config import ModelConfig, PRESETS, get_preset  # noqa: F401

__all__ = ["__version__", "ModelConfig", "PRESETS", "get_preset"]
