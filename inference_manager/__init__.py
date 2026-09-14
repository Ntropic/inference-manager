"""Inference backend manager, GPU scheduler and API gateway."""

__version__ = "0.1.0"

# Configuration must precede Hugging Face (and any future backend runtime imports).
from .config import load_environment as _load_environment

_load_environment()
