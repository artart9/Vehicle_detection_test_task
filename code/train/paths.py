"""Project root for local Mac and Colab (clone or Drive) layouts."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def is_colab() -> bool:
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_BACKEND_VERSION"):
        return True
    if os.path.exists("/content") and "google.colab" in sys.modules:
        return True
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()

    # Repo root = parents of code/train/
    here = Path(__file__).resolve().parent.parent.parent
    if (here / "code" / "train").is_dir():
        return here

    # Legacy Mac working tree (not committed; local convenience)
    mac = Path("/Users/artart9/tfl-vehicle-data")
    if mac.is_dir():
        return mac.resolve()

    return here


def default_device() -> str:
    """Prefer CUDA on Colab, MPS on Apple, else CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"
