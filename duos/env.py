"""Paths, environment detection, versions and logging shared by every stage."""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Dataset folders below the data root `<data>` [USER 2026-12-02]
DATASET_SUBDIRS = {
    "caltech256": "caltech256/256_ObjectCategories",
    "imagenet": "imagenet/val",
    "imagenetv2": "imagenetv2-matched-frequency-format-val",
}
DATASET_ENV_OVERRIDES = {
    "caltech256": "DUOS_CALTECH256_DIR",
    "imagenet": "DUOS_IMAGENET_DIR",
    "imagenetv2": "DUOS_IMAGENETV2_DIR",
}


def artifacts_dir() -> Path:
    """Root for caches, features, checkpoints, logits and logs (never committed)."""
    return Path(os.environ.get("DUOS_ARTIFACTS", REPO_ROOT / "artifacts"))


def configs_dir() -> Path:
    return Path(os.environ.get("DUOS_CONFIGS", REPO_ROOT / "configs"))


def splits_dir() -> Path:
    return Path(os.environ.get("DUOS_SPLITS", REPO_ROOT / "splits"))


def results_dir() -> Path:
    return Path(os.environ.get("DUOS_RESULTS", REPO_ROOT / "results"))


def dataset_dir(name: str) -> Path:
    """Folder of one dataset: a per-dataset override, else `<data>/<subdir>` from DUOS_DATA."""
    if name not in DATASET_SUBDIRS:
        raise KeyError(f"unknown dataset {name!r}; expected one of {sorted(DATASET_SUBDIRS)}")
    override = os.environ.get(DATASET_ENV_OVERRIDES[name])
    if override:
        path = Path(override)
    else:
        root = os.environ.get("DUOS_DATA")
        if not root:
            raise RuntimeError(
                "Set DUOS_DATA to the dataset root (or "
                f"{DATASET_ENV_OVERRIDES[name]} to this dataset's folder)."
            )
        path = Path(root) / DATASET_SUBDIRS[name]
    if not path.is_dir():
        raise FileNotFoundError(f"dataset folder for {name!r} not found: {path}")
    return path


def environment_name() -> str:
    """Which notebook environment is running: local_rtx3080, kaggle, colab or other."""
    explicit = os.environ.get("DUOS_ENV")
    if explicit:
        return explicit
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "local"


def git_commit() -> str | None:
    """Commit of the code that is running, if this is a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def versions() -> dict:
    """Library and hardware versions, stored with every artifact."""
    info: dict = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cudnn"] = torch.backends.cudnn.version()
    except ImportError:
        pass
    for pkg in ("torchvision", "timm", "numpy", "sklearn", "scipy"):
        try:
            module = __import__(pkg)
            info[pkg] = getattr(module, "__version__", "?")
        except ImportError:
            pass
    try:
        from importlib.metadata import version

        info["fvcore"] = version("fvcore")
    except Exception:  # noqa: BLE001 - optional package
        pass
    return info


def run_metadata(**extra) -> dict:
    """Provenance block written next to every artifact."""
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_name(),
        "git_commit": git_commit(),
        "versions": versions(),
    }
    meta.update(extra)
    return meta


def write_json(path: Path, obj) -> None:
    """Write JSON atomically (write to a temporary file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(obj):
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Log to stderr and, if given, to a file (appending)."""
    logger = logging.getLogger("duos")
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        stream = logging.StreamHandler()
        stream.setFormatter(fmt)
        logger.addHandler(stream)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(log_file.resolve())
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == resolved for h in logger.handlers):
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    logger = logging.getLogger("duos")
    if not logger.handlers:
        setup_logging()
    return logger


def relative_to_repo(path: Path) -> str:
    """A path for committed files: relative to the repository when possible, never absolute."""
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name
