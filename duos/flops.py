"""FLOPs counting with fvcore [USER 2026-12-02: G10].

`fvcore.nn.FlopCountAnalysis` on one 224 x 224 image in eval mode. fvcore counts one fused
multiply-add as one operation [LIB fvcore==0.1.5.post20221221: FlopCountAnalysis]. timm's fused
attention is switched off so that the attention matmuls are visible to the tracer
[LIB timm==1.0.31: layers.set_fused_attn, Attention.fused_attn]. Operators fvcore has no counter for
are recorded, not counted.
"""

from __future__ import annotations

import contextlib
import warnings
from dataclasses import dataclass, field

import torch
from torch import nn

from .models import OPERATING_RESOLUTION, ModelSpec, build_model


@dataclass
class FlopCount:
    total: int  # multiply-adds
    by_operator: dict[str, int]
    unsupported: dict[str, int]
    params: int
    resolution: int
    num_classes: int
    extras: dict = field(default_factory=dict)

    @property
    def gflops(self) -> float:
        return self.total / 1e9


@contextlib.contextmanager
def timm_fused_attention_disabled():
    """Turn timm's fused attention off for models created inside the block, then restore it."""
    try:
        import timm.layers.config as tcfg
    except ImportError:  # timm absent: nothing to switch
        yield
        return
    previous = tcfg._USE_FUSED_ATTN  # [LIB timm==1.0.31: layers.config._USE_FUSED_ATTN]
    tcfg.set_fused_attn(False)
    try:
        yield
    finally:
        tcfg._USE_FUSED_ATTN = previous


def disable_fused_attention(model: nn.Module) -> int:
    """Set `fused_attn = False` on every module that has the attribute; returns how many."""
    count = 0
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = False
            count += 1
    return count


def count_flops(model: nn.Module, resolution: int = OPERATING_RESOLUTION) -> FlopCount:
    """Count the multiply-adds of one forward pass of a 1 x 3 x r x r input in eval mode."""
    from fvcore.nn import FlopCountAnalysis

    model = model.eval()
    n_fused = disable_fused_attention(model)
    x = torch.zeros(1, 3, resolution, resolution)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analysis = FlopCountAnalysis(model, x)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        total = int(analysis.total())
        by_op = {k: int(v) for k, v in analysis.by_operator().items()}
        unsupported = {k: int(v) for k, v in analysis.unsupported_ops().items()}
    num_classes = _output_classes(model, x)
    return FlopCount(total, by_op, unsupported, sum(p.numel() for p in model.parameters()), resolution,
                     num_classes, {"fused_attention_modules_disabled": n_fused})


def _output_classes(model: nn.Module, x: torch.Tensor) -> int:
    with torch.no_grad():
        return int(model(x).shape[1])


def count_model(spec: ModelSpec, num_classes: int, resolution: int = OPERATING_RESOLUTION) -> FlopCount:
    """FLOPs of a registry model with the head of the dataset it is used on (1000 or 257 classes)
    [GAP G10]. Weights do not change the count, so the architecture is built without them."""
    with timm_fused_attention_disabled():
        model = build_model(spec, num_classes=num_classes, pretrained=False, resolution=resolution)
    return count_flops(model, resolution)


def flops_balance(flops_small: float, flops_large: float) -> float:
    """FLOPs(small) / FLOPs(large) [P §3.2]."""
    return flops_small / flops_large
