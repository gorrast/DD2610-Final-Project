"""Caltech 256 training: linear probing (LP), then full fine-tuning (FT) from the best LP head
[P App. A.2: "linear probing ... followed by full fine-tuning"].

LP trains a fresh head on features of the frozen backbone. The backbone is in eval mode and LP uses
no augmentation, so its features are computed once and cached; this is the same computation as
running the frozen backbone at every step [GAP G16]. FT trains every parameter with AdamW, a linear
warm-up and cosine annealing, RandAugment, and selects the epoch and trial by validation accuracy
[USER 2026-12-02][GAP G18, G19, G20].

Every FT trial checkpoints after each epoch and resumes from its last completed epoch. Data order
and augmentation are seeded per (epoch, sample), and the RNG states are saved, so a resumed trial
repeats the uninterrupted one (bit for bit on CPU) [GAP G22].
"""

from __future__ import annotations

import contextlib
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from .data import EpochSampler, SeededAugmentDataset, default_num_workers, make_loader
from .env import get_logger, read_json, write_json
from .gpu import autocast_dtype

LP_EPOCHS = 8  # [USER 2026-12-02]
FT_EPOCHS = 16  # [USER 2026-12-02]
FT_WARMUP_EPOCHS = 2  # [USER 2026-12-02]
LP_WARMUP_EPOCHS = 0  # [GAP G16]
WEIGHT_DECAY = 1e-6  # [USER 2026-12-02] FT; LP uses the same value [GAP G16]
SEED = 0  # [USER 2026-12-02] one seed per trial [GAP G22]
DIVERGENCE_CHECK_STEPS = 20


@dataclass
class TrialConfig:
    phase: str  # "lp" or "ft"
    lr: float
    epochs: int
    warmup_epochs: int
    batch: int  # samples per optimizer step
    micro_batch: int  # samples per forward pass (gradient accumulation if smaller than batch)
    precision: str = "fp32"  # "fp32" or "bf16" (autocast)
    weight_decay: float = WEIGHT_DECAY
    seed: int = SEED
    channels_last: bool = False  # memory layout only; no effect on the method
    grad_checkpointing: bool = False  # recompute activations in backward to save memory [DEV]

    @property
    def accumulation(self) -> int:
        if self.batch % self.micro_batch:
            raise ValueError(f"micro-batch {self.micro_batch} does not divide batch {self.batch}")
        return self.batch // self.micro_batch


def lr_at(step: int, base_lr: float, total_steps: int, warmup_steps: int) -> float:
    """Learning rate of optimizer step `step` (0-based) [GAP G18].

    Linear warm-up from 0: steps 0..W-1 use base * (step + 1) / W. Then cosine annealing towards 0
    over the remaining steps: base * (1 + cos(pi * (step - W) / (total - W))) / 2.
    """
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    span = max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / span))


def better(candidate: dict, incumbent: dict | None) -> bool:
    """Selection order: higher validation accuracy, then lower validation NLL [GAP G20]."""
    if incumbent is None:
        return True
    if candidate["val_acc"] != incumbent["val_acc"]:
        return candidate["val_acc"] > incumbent["val_acc"]
    return candidate["val_nll"] < incumbent["val_nll"]


def steps_per_epoch(n: int, batch: int) -> int:
    """Whole optimizer steps per epoch; the last incomplete batch is dropped [GAP G21]."""
    steps = n // batch
    if steps < 1:
        raise ValueError(f"{n} training samples is less than one batch of {batch}")
    return steps


def _loader_generator(seed: int) -> torch.Generator:
    """A private generator for the DataLoader's worker base seed, so that creating loaders never
    consumes the global RNG (needed for exact resumption)."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _state_to_cpu(module: nn.Module) -> dict:
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------
# Feature extraction and linear probing


@torch.no_grad()
def extract_features(feature_extractor: nn.Module, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 features of the frozen backbone in eval mode [GAP G16]."""
    feature_extractor = feature_extractor.to(device).eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(feature_extractor(x.to(device, non_blocking=True)).float().cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(feats), torch.cat(labels).long()


def new_head(in_features: int, num_classes: int, seed: int = SEED) -> nn.Linear:
    """Fresh classification head with PyTorch's default initialisation under a fixed seed [GAP G21]."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Linear(in_features, num_classes)


@torch.no_grad()
def _score_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    logits = logits.float()
    correct = int((logits.argmax(1) == labels).sum())
    nll = float(F.cross_entropy(logits.double(), labels, reduction="sum"))
    n = len(labels)
    return {"val_acc": correct / n, "val_nll": nll / n, "val_correct": correct, "val_n": n}


def train_linear_probe(train_x: torch.Tensor, train_y: torch.Tensor, val_x: torch.Tensor, val_y: torch.Tensor,
                       cfg: TrialConfig, num_classes: int, device: torch.device,
                       log_prefix: str = "") -> tuple[dict, dict]:
    """One LP trial on cached features [GAP G16]: AdamW, per-step cosine schedule without warm-up,
    best epoch by validation accuracy then NLL. Returns (result, state dict of the best head)."""
    log = get_logger()
    n, dim = train_x.shape
    spe = steps_per_epoch(n, cfg.batch)
    total = spe * cfg.epochs
    warm = spe * cfg.warmup_epochs
    head = new_head(dim, num_classes, cfg.seed).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)  # [P App. A.2]
    tx, ty, vx, vy = train_x.to(device), train_y.to(device), val_x.to(device), val_y.to(device)
    sampler = EpochSampler(n, spe * cfg.batch, cfg.seed)
    history, best, best_state = [], None, None
    step = 0
    for epoch in range(cfg.epochs):
        t0 = time.time()
        perm = sampler.permutation(epoch).to(device)
        head.train()
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        for i in range(spe):
            idx = perm[i * cfg.batch:(i + 1) * cfg.batch]
            lr = lr_at(step, cfg.lr, total, warm)
            for group in opt.param_groups:
                group["lr"] = lr
            loss = F.cross_entropy(head(tx[idx]), ty[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += loss.detach().double()
        head.eval()
        with torch.no_grad():
            rec = _score_logits(head(vx), vy)
        rec.update(epoch=epoch + 1, train_loss=float(loss_sum) / spe, lr_last=lr, seconds=time.time() - t0)
        history.append(rec)
        if better(rec, best):
            best, best_state = rec, _state_to_cpu(head)
        log.info("%sLP lr=%.3g epoch %d/%d: train loss %.4f, val acc %.4f, val NLL %.4f", log_prefix, cfg.lr,
                 epoch + 1, cfg.epochs, rec["train_loss"], rec["val_acc"], rec["val_nll"])
    result = {"phase": "lp", "config": asdict(cfg), "steps_per_epoch": spe, "history": history, "best": best,
              "status": "finished"}
    return result, best_state


# ----------------------------------------------------------------------------------------------
# Fine-tuning


@torch.no_grad()
def evaluate_model(model: nn.Module, loader, device: torch.device, dtype=None, channels_last: bool = False) -> dict:
    """Validation accuracy and NLL at the training precision [GAP G20]."""
    model.eval()
    device_type = device.type
    correct, nll_sum, n = 0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), torch.as_tensor(y).to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type, dtype=dtype or torch.float32, enabled=dtype is not None):
            logits = model(x)
        logits = logits.float()
        correct += int((logits.argmax(1) == y).sum())
        nll_sum += float(F.cross_entropy(logits.double(), y, reduction="sum"))
        n += len(y)
    return {"val_acc": correct / n, "val_nll": nll_sum / n, "val_correct": correct, "val_n": n}


@contextlib.contextmanager
def bn_running_stats_frozen(model: nn.Module):
    """Keep BatchNorm running statistics fixed (momentum 0) inside the block.

    With activation checkpointing the backward pass re-runs the forward of each checkpointed block;
    in training mode that would update the running statistics a second time. Freezing them during
    the backward pass keeps one update per step, as without checkpointing; the batch statistics used
    for normalisation are recomputed from the same inputs [LIB torch==2.14.1: nn.BatchNorm2d.forward].
    """
    saved = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.momentum is not None:
            saved.append((module, module.momentum))
            module.momentum = 0.0
    try:
        yield
    finally:
        for module, momentum in saved:
            module.momentum = momentum


def enable_grad_checkpointing(model: nn.Module) -> None:
    if not hasattr(model, "set_grad_checkpointing"):
        raise ValueError(f"{type(model).__name__} does not support activation checkpointing")
    model.set_grad_checkpointing(True)  # [LIB timm==1.0.31: ResNet.set_grad_checkpointing, checkpoint_seq]


def train_step_micro(model: nn.Module, x: torch.Tensor, y: torch.Tensor, cfg: TrialConfig, dtype, scaler,
                     device_type: str) -> torch.Tensor:
    """Forward and backward of one micro-batch; gradients accumulate as the mean over the full batch."""
    if cfg.channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device_type, dtype=dtype or torch.float32, enabled=dtype is not None):
        logits = model(x)
    loss = F.cross_entropy(logits.float(), y)
    with bn_running_stats_frozen(model) if cfg.grad_checkpointing else contextlib.nullcontext():
        scaler.scale(loss / cfg.accumulation).backward()
    return loss.detach()


def optimizer_step(opt: torch.optim.Optimizer, scaler, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = lr
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)


def run_ft_trial(model_factory: Callable[[], nn.Module], train_base, val_set, cfg: TrialConfig, trial_dir: Path,
                 device: torch.device, num_workers: int | None = None, eval_batch: int | None = None,
                 stop_after_epochs: int | None = None, log_prefix: str = "") -> dict:
    """One FT trial with per-epoch checkpoints; resumes from `trial_dir/last.pt` if present."""
    log = get_logger()
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    result_path, last_path, best_path = trial_dir / "result.json", trial_dir / "last.pt", trial_dir / "best.pt"
    if result_path.exists():
        return read_json(result_path)
    dtype, needs_scaler, dev_note = autocast_dtype(cfg.precision)
    if device.type != "cuda":
        needs_scaler = False
    device_type = device.type
    n = len(train_base)
    spe = steps_per_epoch(n, cfg.batch)
    total, warm = spe * cfg.epochs, spe * cfg.warmup_epochs
    eval_batch = eval_batch or min(256, 2 * cfg.micro_batch)

    torch.manual_seed(cfg.seed)  # [GAP G22] seeds the CPU and CUDA generators (stochastic depth)
    model = model_factory().to(device)
    if cfg.grad_checkpointing:
        enable_grad_checkpointing(model)  # [DEV] memory; same computation up to rounding
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)  # [P App. A.2]
    scaler = torch.amp.GradScaler(device_type, enabled=needs_scaler)  # [DEV] only without native bf16
    state = {"epoch": 0, "step": 0, "history": [], "best": None, "status": "running"}
    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        state = ckpt["state"]
        torch.set_rng_state(ckpt["rng_cpu"])
        if device.type == "cuda" and ckpt.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        log.info("%sFT lr=%.3g: resuming after epoch %d", log_prefix, cfg.lr, state["epoch"])

    train_ds = SeededAugmentDataset(train_base, cfg.seed)  # [GAP G22] augmentation seeded per sample
    sampler = EpochSampler(n, spe * cfg.batch, cfg.seed)
    train_loader = make_loader(train_ds, cfg.micro_batch, sampler=sampler, num_workers=num_workers,
                               generator=_loader_generator(cfg.seed))
    val_workers = min(4, default_num_workers() if num_workers is None else num_workers)  # eval transform is cheap
    val_loader = make_loader(val_set, eval_batch, num_workers=val_workers, generator=_loader_generator(cfg.seed + 1))
    lr = lr_at(state["step"], cfg.lr, total, warm)
    for epoch in range(state["epoch"], cfg.epochs):
        sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        bad = torch.zeros((), device=device, dtype=torch.bool)
        micro, diverged = 0, False
        opt.zero_grad(set_to_none=True)
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), torch.as_tensor(y).to(device, non_blocking=True)
            loss = train_step_micro(model, x, y, cfg, dtype, scaler, device_type)
            bad |= ~torch.isfinite(loss)
            loss_sum += loss.double()
            micro += 1
            if micro % cfg.accumulation == 0:
                lr = lr_at(state["step"], cfg.lr, total, warm)  # [GAP G18] per optimizer step
                optimizer_step(opt, scaler, lr)
                state["step"] += 1
                if state["step"] % DIVERGENCE_CHECK_STEPS == 0 and bool(bad):
                    diverged = True
                    break
        if diverged or bool(bad):
            state["status"] = "diverged"
            state["diverged_epoch"] = epoch + 1
            log.warning("%sFT lr=%.3g diverged (non-finite loss) in epoch %d; trial stopped", log_prefix,
                        cfg.lr, epoch + 1)
            break
        rec = evaluate_model(model, val_loader, device, dtype, cfg.channels_last)
        rec.update(epoch=epoch + 1, train_loss=float(loss_sum) / max(1, micro), lr_last=lr,
                   seconds=time.time() - t0)
        state["history"].append(rec)
        if better(rec, state["best"]):
            state["best"] = rec
            _atomic_save(_state_to_cpu(model), best_path)
        state["epoch"] = epoch + 1
        _atomic_save({
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
            "state": state, "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }, last_path)
        log.info("%sFT lr=%.3g epoch %d/%d: train loss %.4f, val acc %.4f, val NLL %.4f, %.0f s", log_prefix,
                 cfg.lr, epoch + 1, cfg.epochs, rec["train_loss"], rec["val_acc"], rec["val_nll"], rec["seconds"])
        if stop_after_epochs is not None and state["epoch"] >= stop_after_epochs and state["epoch"] < cfg.epochs:
            return {"status": "interrupted", "epoch": state["epoch"]}

    if state["status"] == "running":
        state["status"] = "finished"
    result = {"phase": "ft", "config": asdict(cfg), "steps_per_epoch": spe, "history": state["history"],
              "best": state["best"], "status": state["status"], "diverged_epoch": state.get("diverged_epoch"),
              "precision_note": dev_note, "autocast_dtype": str(dtype) if dtype is not None else "float32",
              "grad_scaler": needs_scaler, "checkpoint": "best.pt" if state["best"] is not None else None}
    write_json(result_path, result)
    if last_path.exists():
        last_path.unlink()
    return result


def select_trial(results: list[dict]) -> dict | None:
    """The trial whose best epoch is best by validation accuracy, then NLL [USER 2026-12-02][GAP G20]."""
    chosen = None
    for res in results:
        if res.get("best") is not None and better(res["best"], chosen["best"] if chosen else None):
            chosen = res
    return chosen


# ----------------------------------------------------------------------------------------------
# Memory test


def measure_train_step(model: nn.Module, cfg: TrialConfig, num_classes: int, device: torch.device,
                       resolution: int = 224, steps: int = 2, eval_batch: int | None = None) -> dict:
    """Peak GPU memory of full FT optimizer steps (forward, backward, AdamW) and of a validation pass.

    Random inputs; the model is trained in place, so pass a throwaway copy. Returns
    {"fits": bool, "peak_mib": float, "seconds_per_step": float, "error": str|None}.
    """
    dtype, needs_scaler, _ = autocast_dtype(cfg.precision)
    device_type = device.type
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    out = {"fits": False, "peak_mib": None, "seconds_per_step": None, "error": None}
    try:
        model = model.to(device)
        if cfg.grad_checkpointing:
            enable_grad_checkpointing(model)
        if cfg.channels_last:
            model = model.to(memory_format=torch.channels_last)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=cfg.weight_decay)
        scaler = torch.amp.GradScaler(device_type, enabled=needs_scaler and device_type == "cuda")
        times = []
        for _ in range(steps):
            torch.cuda.synchronize(device)
            t0 = time.time()
            for _ in range(cfg.accumulation):
                x = torch.randn(cfg.micro_batch, 3, resolution, resolution, device=device)
                y = torch.randint(0, num_classes, (cfg.micro_batch,), device=device)
                train_step_micro(model, x, y, cfg, dtype, scaler, device_type)
            optimizer_step(opt, scaler, 1e-6)
            torch.cuda.synchronize(device)
            times.append(time.time() - t0)
        model.eval()
        eb = eval_batch or min(256, 2 * cfg.micro_batch)
        with torch.no_grad(), torch.autocast(device_type, dtype=dtype or torch.float32, enabled=dtype is not None):
            x = torch.randn(eb, 3, resolution, resolution, device=device)
            if cfg.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            model(x)
        torch.cuda.synchronize(device)
        out.update(fits=True, seconds_per_step=min(times))
    except torch.OutOfMemoryError as exc:
        # Keep only the first sentence: the rest of PyTorch's message lists other processes on the GPU.
        first = str(exc).split(". ", 2)
        out["error"] = "OutOfMemoryError: " + ". ".join(first[:2]).strip()
    finally:
        out["peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        out["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
        del model
        torch.cuda.empty_cache()
    return out
