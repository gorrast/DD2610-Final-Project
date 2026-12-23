"""Logit computation and storage.

Saved logits are always computed in fp32 (no autocast) [GAP G20], with the evaluation transform of
each checkpoint at 224 x 224 [GAP G12]. Each file holds the logits (float32), the labels and the
relative image paths, with a JSON sidecar recording how they were made.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import artifacts_dir, read_json, run_metadata, write_json


@dataclass
class LogitSet:
    logits: np.ndarray  # float32 (n, C)
    labels: np.ndarray  # int64 (n,)
    relpaths: np.ndarray  # str (n,)
    meta: dict

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, mask: np.ndarray) -> "LogitSet":
        return LogitSet(self.logits[mask], self.labels[mask], self.relpaths[mask], dict(self.meta))


def logits_dir() -> Path:
    return artifacts_dir() / "logits"


def logits_path(dataset: str, model_key: str, split: str) -> Path:
    return logits_dir() / dataset / model_key / f"{split}.npz"


@torch.no_grad()
def compute_logits(model: nn.Module, loader, device: torch.device, channels_last: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """fp32 logits of `model` in eval mode over `loader` [GAP G20]."""
    model = model.to(device).eval()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    outs, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        outs.append(model(x).float().cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(outs).numpy(), torch.cat(labels).numpy().astype(np.int64)


def save_logits(path: Path, logits: np.ndarray, labels: np.ndarray, relpaths, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    relpaths = np.asarray(list(relpaths), dtype=str)
    if not (len(logits) == len(labels) == len(relpaths)):
        raise ValueError("logits, labels and relpaths differ in length")
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, logits=logits, labels=np.asarray(labels, dtype=np.int64), relpaths=relpaths)
    tmp.replace(path)
    meta = dict(meta)
    meta.update(n=int(len(labels)), num_classes=int(logits.shape[1]), sha256=_sha256(path))
    write_json(path.with_suffix(".json"), meta)


def load_logits(path: Path) -> LogitSet:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        logits, labels, relpaths = data["logits"], data["labels"], data["relpaths"]
    meta_path = path.with_suffix(".json")
    meta = read_json(meta_path) if meta_path.exists() else {}
    return LogitSet(logits, labels, relpaths, meta)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_and_save(model: nn.Module, loader, device: torch.device, path: Path, relpaths, expected_labels,
                 meta: dict, channels_last: bool = False) -> dict:
    """Compute logits, check the labels came back in the listed order, and save."""
    t0 = time.time()
    logits, labels = compute_logits(model, loader, device, channels_last)
    if not np.array_equal(labels, np.asarray(expected_labels)):
        raise RuntimeError(f"labels returned by the loader differ from the listing for {path}")
    info = run_metadata(seconds=round(time.time() - t0, 1), **meta)
    save_logits(path, logits, labels, relpaths, info)
    return info
