"""Shared defaults for preparing and loading the video model."""

import os
from pathlib import Path

FLUX_REPO = "black-forest-labs/FLUX.2-klein-4B"
CACHE_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
DEFAULT_CHECKPOINT = CACHE_ROOT / "magentaviz" / "flux2-klein-4b-int8-diffusers-037"


def checkpoint_ready(path):
    return (path / "config.json").is_file() and (path / "diffusion_pytorch_model.bin").is_file()
