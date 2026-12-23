"""Clean-room reproduction of "Asymmetric Duos: Sidekicks Improve Uncertainty" (Part B).

Importing this package first points every model-weight and tool cache into the artifacts folder,
unless the caller already set them, so that no shared cache on the machine is used
[USER 2026-12-02]. It must therefore be imported before torch.hub, timm or huggingface_hub
resolve their cache locations.
"""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"


def _set_cache_defaults() -> None:
    repo = Path(__file__).resolve().parent.parent
    artifacts = Path(os.environ.get("DUOS_ARTIFACTS", repo / "artifacts"))
    cache = Path(os.environ.get("DUOS_CACHE", artifacts / "cache"))
    defaults = {
        "HF_HOME": cache / "hf",  # [USER 2026-12-02] HF_HOME under artifacts/
        "TORCH_HOME": cache / "torch",  # [USER 2026-12-02] TORCH_HOME under artifacts/
        "MPLCONFIGDIR": cache / "matplotlib",
        "FVCORE_CACHE": cache / "fvcore",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, str(value))


_set_cache_defaults()
