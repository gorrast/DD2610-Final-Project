"""GPU checks: wait until the GPU is idle before a job, and pick the autocast dtype.

Only GPU-level counters are queried (`nvidia-smi --query-gpu`); the process list is never read,
and no process is ever stopped [USER 2026-12-02].
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass

from .env import get_logger


@dataclass
class GpuState:
    index: int
    name: str
    memory_used_mib: float
    memory_total_mib: float
    utilization_pct: float


def query_gpus() -> list[GpuState] | None:
    """Current memory use and utilisation of each GPU, or None if nvidia-smi is unavailable."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    states = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            states.append(GpuState(int(parts[0]), parts[1], float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return states


def is_idle(state: GpuState, max_memory_mib: float, max_utilization_pct: float) -> bool:
    return state.memory_used_mib <= max_memory_mib and state.utilization_pct <= max_utilization_pct


def wait_for_idle_gpu(
    index: int = 0,
    max_memory_mib: float = 2500.0,
    max_utilization_pct: float = 20.0,
    consecutive: int = 3,
    poll_seconds: float = 10.0,
    busy_poll_seconds: float = 60.0,
    timeout_seconds: float | None = None,
) -> bool:
    """Block until GPU `index` looks idle on `consecutive` polls in a row.

    "Idle" means at most `max_memory_mib` in use (the desktop alone uses about 1.5 GB on the local
    3080) and at most `max_utilization_pct` utilisation. Returns False on timeout, True otherwise
    (also when nvidia-smi is missing, in which case there is nothing to wait for).
    """
    log = get_logger()
    start = time.monotonic()
    ok_count = 0
    announced = False
    while True:
        states = query_gpus()
        if states is None:
            log.warning("nvidia-smi not available; not waiting for an idle GPU")
            return True
        state = next((s for s in states if s.index == index), None)
        if state is None:
            log.warning("GPU %d not listed by nvidia-smi; not waiting", index)
            return True
        if is_idle(state, max_memory_mib, max_utilization_pct):
            ok_count += 1
            if ok_count >= consecutive:
                if announced:
                    log.info("GPU %d is idle again (%.0f MiB used, %.0f%% util)", index,
                             state.memory_used_mib, state.utilization_pct)
                return True
            time.sleep(poll_seconds)
            continue
        ok_count = 0
        if not announced:
            log.info("GPU %d is busy (%.0f MiB used, %.0f%% util); waiting", index,
                     state.memory_used_mib, state.utilization_pct)
            announced = True
        if timeout_seconds is not None and time.monotonic() - start > timeout_seconds:
            log.warning("gave up waiting for GPU %d after %.0f s", index, timeout_seconds)
            return False
        time.sleep(busy_poll_seconds)


def autocast_dtype(precision: str):
    """Map a model's training precision to an autocast dtype and a flag for gradient scaling.

    "bf16" uses bfloat16 autocast [USER 2026-12-02]. On GPUs without bf16 support (P100, T4 on
    Kaggle/Colab) it falls back to float16 with a gradient scaler [DEV]; the fallback is reported
    in the run metadata by the caller. "fp32" disables autocast.
    """
    import torch

    if precision == "fp32":
        return None, False, None
    if precision != "bf16":
        raise ValueError(f"unknown precision {precision!r}")
    if torch.cuda.is_available() and native_bf16():
        return torch.bfloat16, False, None
    if torch.cuda.is_available():
        return torch.float16, True, "fp16 autocast with GradScaler: this GPU has no native bf16 [DEV]"
    # CPU (tests only): bfloat16 autocast is supported on CPU.
    return torch.bfloat16, False, None


def native_bf16() -> bool:
    """True if the current CUDA device computes in bf16 natively (compute capability >= 8).

    `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, which also reports
    emulated bf16 on older GPUs [LIB torch==2.14.1: cuda.is_bf16_supported]; emulation is not
    what the bf16 rule is about, so native support is required here.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 8


def cap_gpu_memory(device=None, reserve_mib: float = 256.0) -> dict:
    """Cap PyTorch's caching allocator at the GPU memory that is free when the job starts.

    The Windows driver can serve allocations beyond the physical VRAM from shared system memory,
    which makes an over-size configuration run very slowly instead of failing (seen in this session:
    the memory test stalled at full VRAM without an out-of-memory error) [PRIOR][GAP G21]. With the
    cap, PyTorch raises an out-of-memory error instead [LIB torch==2.14.1:
    cuda.set_per_process_memory_fraction, cuda.mem_get_info].
    """
    import torch

    if not torch.cuda.is_available():
        return {}
    index = getattr(device, "index", device)
    index = torch.cuda.current_device() if index is None else int(index)
    free, total = torch.cuda.mem_get_info(index)
    allowed = max(0.0, free - reserve_mib * 2**20)
    torch.cuda.set_per_process_memory_fraction(min(1.0, allowed / total), index)
    info = {"free_mib": round(free / 2**20), "total_mib": round(total / 2**20), "cap_mib": round(allowed / 2**20)}
    get_logger().info("GPU memory cap for this process: %d MiB (free at start %d of %d MiB)", info["cap_mib"],
                      info["free_mib"], info["total_mib"])
    return info
