"""Model registry: the eight models of the 2026-12-02 scope, their heads, transforms and training plan."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from .env import configs_dir, read_json

OPERATING_RESOLUTION = 224  # [GAP G12] every model, every stage; FLOPs are counted at 224 [USER 2026-12-02]

# Learning-rate grids [USER 2026-12-02]
LP_GRID = (1.4e-3, 1.8e-3, 2.5e-3, 3.4e-3)
LP_GRID_HALF = (7e-4, 9e-4, 1.25e-3, 1.7e-3)  # batch 32: LP_GRID x sqrt(32/128) = 1/2
RESNET_FT_GRID = (3.7e-5, 5.9e-5, 9.4e-5, 1.5e-4)
RESNET_FT_GRID_HALF = (1.85e-5, 2.95e-5, 4.7e-5, 7.5e-5)  # batch 32: x 1/2
CONVNEXT_FT_GRID = (1.26e-6, 3.22e-6, 5.23e-6, 1.08e-5, 2.25e-5, 2.70e-5)
VIT_FT_GRID = (1.18e-6, 3.21e-6, 1.03e-5, 2.96e-5, 1.11e-4, 2.59e-4)

VIT_KEY = "vit_b16_clip"
VIT_RUNNER_UP_KEY = "vit_b16_clip_runnerup"  # G9 runner-up, ImageNet and V2 only (G9 sensitivity)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    role: str  # "base" or "sidekick"
    source: str  # "torchvision" or "timm"
    arch: str  # torchvision builder or timm architecture
    weights: str  # torchvision weights enum ("ResNet18_Weights.IMAGENET1K_V1") or timm tag
    precision: str  # FT precision on Caltech: "bf16" or "fp32"
    batch: int | None  # effective batch; None = read from configs/batch_plan.json
    micro_batch: int | None  # micro-batch for gradient accumulation (bases only)
    ft_lrs: tuple[float, ...] | None
    lp_lrs: tuple[float, ...] | None


# [USER 2026-12-02] models, weights, roles, batch sizes, precision and grids
_REGISTRY: dict[str, ModelSpec] = {
    "convnext_base": ModelSpec("convnext_base", "ConvNeXt-B", "base", "torchvision", "convnext_base",
                               "ConvNeXt_Base_Weights.IMAGENET1K_V1", "bf16", 128, 32, CONVNEXT_FT_GRID, LP_GRID),
    VIT_KEY: ModelSpec(VIT_KEY, "ViT-B/16 CLIP", "base", "timm", "", "", "bf16", 128, 64, VIT_FT_GRID, LP_GRID),
    "resnet10t": ModelSpec("resnet10t", "ResNet-10T", "sidekick", "timm", "resnet10t", "resnet10t.c3_in1k",
                           "fp32", 128, None, RESNET_FT_GRID, LP_GRID),
    "resnet18": ModelSpec("resnet18", "ResNet-18", "sidekick", "torchvision", "resnet18",
                          "ResNet18_Weights.IMAGENET1K_V1", "fp32", 128, None, RESNET_FT_GRID, LP_GRID),
    "resnet50": ModelSpec("resnet50", "ResNet-50", "sidekick", "torchvision", "resnet50",
                          "ResNet50_Weights.IMAGENET1K_V1", "fp32", None, None, None, None),
    "resnet101": ModelSpec("resnet101", "ResNet-101", "sidekick", "torchvision", "resnet101",
                           "ResNet101_Weights.IMAGENET1K_V1", "fp32", None, None, None, None),
    "resnet152": ModelSpec("resnet152", "ResNet-152", "sidekick", "torchvision", "resnet152",
                           "ResNet152_Weights.IMAGENET1K_V1", "fp32", 32, None, RESNET_FT_GRID_HALF, LP_GRID_HALF),
    "resnet200d": ModelSpec("resnet200d", "ResNet-200D", "sidekick", "timm", "resnet200d", "resnet200d.ra2_in1k",
                            "fp32", 32, None, RESNET_FT_GRID_HALF, LP_GRID_HALF),
}

BASES = ("convnext_base", VIT_KEY)
SIDEKICKS = ("resnet10t", "resnet18", "resnet50", "resnet101", "resnet152", "resnet200d")
ALL_MODELS = BASES + SIDEKICKS


# ----------------------------------------------------------------------------------------------
# Committed decisions that complete the registry


def g9_choice_path() -> Path:
    return configs_dir() / "g9_choice.json"


def batch_plan_path() -> Path:
    return configs_dir() / "batch_plan.json"


def _g9_tag(which: str = "chosen") -> str:
    path = g9_choice_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `python -m duos g9` (G9 rule) before using the ViT base model")
    return read_json(path)[which]


def _batch_plan() -> dict:
    path = batch_plan_path()
    return read_json(path) if path.exists() else {}


def get_spec(key: str, vit_tag: str | None = None) -> ModelSpec:
    """Registry entry with the committed G9 choice and batch plan filled in."""
    if key == VIT_RUNNER_UP_KEY:
        tag = vit_tag or _g9_tag("runner_up")
        return replace(_REGISTRY[VIT_KEY], key=VIT_RUNNER_UP_KEY, label="ViT-B/16 CLIP (G9 runner-up)",
                       arch=tag.split(".", 1)[0], weights=tag)
    if key not in _REGISTRY:
        raise KeyError(f"unknown model {key!r}; expected one of {ALL_MODELS}")
    spec = _REGISTRY[key]
    if key == VIT_KEY:
        tag = vit_tag or _g9_tag()
        spec = replace(spec, arch=tag.split(".", 1)[0], weights=tag)
    if spec.batch is None:
        plan = _batch_plan().get(key)
        if plan is None:
            raise FileNotFoundError(
                f"{batch_plan_path()} has no entry for {key}: run `python -m duos memfit` first "
                "([USER 2026-12-02] batch 128 if a full fp32 FT step fits, otherwise 32)")
        batch = int(plan["batch"])
        if batch == 128:
            spec = replace(spec, batch=128, ft_lrs=RESNET_FT_GRID, lp_lrs=LP_GRID)
        elif batch == 32:
            spec = replace(spec, batch=32, ft_lrs=RESNET_FT_GRID_HALF, lp_lrs=LP_GRID_HALF)
        else:
            raise ValueError(f"batch plan for {key} must be 128 or 32, got {batch}")
    override = _batch_plan().get(key, {}).get("micro_batch_override")
    if override:
        spec = replace(spec, micro_batch=int(override))  # [DEV] recorded in batch_plan.json
    return spec


def micro_batch(spec: ModelSpec) -> int:
    """Samples per forward pass: the micro-batch for accumulating bases, else the real batch."""
    return spec.micro_batch or spec.batch


def label(key: str) -> str:
    if key == VIT_RUNNER_UP_KEY:
        return "ViT-B/16 CLIP (G9 runner-up)"
    return _REGISTRY[key].label


def role(key: str) -> str:
    return _REGISTRY[VIT_KEY if key == VIT_RUNNER_UP_KEY else key].role


def grad_checkpointing(key: str) -> bool:
    """Activation checkpointing, used only where the memory test found no other way to run the
    group's batch size in fp32 [DEV]."""
    return bool(_batch_plan().get(key, {}).get("grad_checkpointing", False))


def layout_channels_last(key: str) -> bool:
    """Memory layout chosen by the memory and speed test for this model (no effect on the method)."""
    return bool(_batch_plan().get(key, {}).get("channels_last", False))


# ----------------------------------------------------------------------------------------------
# Building models


def _tv_weights(name: str):
    import torchvision.models as tvm

    enum_name, member = name.split(".")
    return getattr(getattr(tvm, enum_name), member)


def _timm_cfg(tag: str) -> dict:
    from timm.models import get_pretrained_cfg

    cfg = get_pretrained_cfg(tag)
    if cfg is None:
        raise KeyError(f"timm has no pretrained config for {tag!r}")
    return cfg.to_dict()


def _is_vit(spec: ModelSpec) -> bool:
    return spec.source == "timm" and spec.arch.startswith("vit_")


def build_model(key: str | ModelSpec, num_classes: int = 1000, pretrained: bool = True,
                head_seed: int = 0, resolution: int = OPERATING_RESOLUTION) -> nn.Module:
    """A model with its ImageNet head, or with a fresh `num_classes` head.

    The fresh head is PyTorch's default `nn.Linear` initialisation under `head_seed` [GAP G21]
    [LIB torch==2.14.1: nn.Linear.reset_parameters]. A ViT built for a resolution other than its
    native one gets timm's resampled position embeddings [GAP G12].
    """
    spec = key if isinstance(key, ModelSpec) else get_spec(key)
    if spec.source == "torchvision":
        import torchvision.models as tvm

        builder = getattr(tvm, spec.arch)
        # Library-default regularisation, e.g. ConvNeXt-B stochastic depth 0.5 [GAP G25] [LIB L6]
        model = builder(weights=_tv_weights(spec.weights) if pretrained else None)
    else:
        import timm

        kwargs = {}
        if _is_vit(spec):
            kwargs["img_size"] = resolution
        # The full tag selects the checkpoint's pretrained_cfg even without weights [LIB timm==1.0.31: create_model]
        model = timm.create_model(spec.weights, pretrained=pretrained, num_classes=1000, **kwargs)
    if num_classes != 1000:
        reset_head(model, spec, num_classes, head_seed)
    return model


def head_name(model: nn.Module, spec: ModelSpec) -> str:
    if spec.source == "torchvision":
        if spec.arch.startswith("resnet"):
            return "fc"
        if spec.arch.startswith("convnext"):
            return "classifier.2"
        raise ValueError(spec.arch)
    return model.pretrained_cfg.get("classifier", "head") if hasattr(model, "pretrained_cfg") else "head"


def get_head(model: nn.Module, spec: ModelSpec) -> nn.Linear:
    head = model.get_submodule(head_name(model, spec))
    if not isinstance(head, nn.Linear):
        raise TypeError(f"head of {spec.key} is {type(head).__name__}, expected Linear")
    return head


def set_head(model: nn.Module, spec: ModelSpec, linear: nn.Linear) -> None:
    name = head_name(model, spec)
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, linear)
    if hasattr(model, "num_classes"):
        model.num_classes = linear.out_features


def reset_head(model: nn.Module, spec: ModelSpec, num_classes: int, seed: int) -> nn.Linear:
    """Replace the classification head by a fresh Linear layer [P App. A.2: LP trains the final head]."""
    old = get_head(model, spec)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        new = nn.Linear(old.in_features, num_classes)  # [GAP G21] PyTorch default initialisation
    set_head(model, spec, new)
    return new


class FeatureExtractor(nn.Module):
    """The model up to (not including) its classification head; shares the model's modules."""

    def __init__(self, model: nn.Module, spec: ModelSpec):
        super().__init__()
        self.model = model
        self.spec = spec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m, spec = self.model, self.spec
        if spec.source == "torchvision" and spec.arch.startswith("resnet"):
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
            return torch.flatten(m.avgpool(x), 1)
        if spec.source == "torchvision" and spec.arch.startswith("convnext"):
            x = m.avgpool(m.features(x))
            return m.classifier[1](m.classifier[0](x))
        return m.forward_head(m.forward_features(x), pre_logits=True)


# ----------------------------------------------------------------------------------------------
# Transforms


def _interpolation(name: str):
    from torchvision.transforms import InterpolationMode

    return {"bilinear": InterpolationMode.BILINEAR, "bicubic": InterpolationMode.BICUBIC,
            "nearest": InterpolationMode.NEAREST}[name]


def eval_transform(spec: ModelSpec, resolution: int = OPERATING_RESOLUTION, native: bool = False):
    """Evaluation preprocessing at 224 x 224 with the checkpoint's own normalisation,
    interpolation and crop ratio [GAP G12].

    torchvision weights use their own `transforms()` (resize 232 or 256, centre crop 224, bilinear)
    [LIB torchvision==0.29.1: weights.transforms()]. timm checkpoints use `pretrained_cfg`
    [LIB timm==1.0.31: get_pretrained_cfg]: the crop ratio belonging to 224 if the checkpoint lists
    one (its test size), else its default crop ratio. `native=True` uses the checkpoint's own
    evaluation size instead (only for the G9 table).
    """
    if spec.source == "torchvision":
        if resolution != 224:
            raise ValueError("torchvision weights are evaluated at their own 224 crop")
        return _tv_weights(spec.weights).transforms()
    from timm.data import create_transform

    cfg = _timm_cfg(spec.weights)
    test_size = cfg.get("test_input_size")
    if native:
        size = (test_size or cfg["input_size"])[-1]
        crop_pct = cfg.get("test_crop_pct") if test_size else cfg.get("crop_pct")
    else:
        size = resolution
        if test_size and test_size[-1] == resolution and cfg.get("test_crop_pct"):
            crop_pct = cfg["test_crop_pct"]
        else:
            crop_pct = cfg.get("crop_pct")
    return create_transform(
        input_size=(3, size, size), interpolation=cfg["interpolation"], mean=cfg["mean"], std=cfg["std"],
        crop_pct=crop_pct, crop_mode=cfg.get("crop_mode") or "center", is_training=False,
    )


def native_resolution(spec: ModelSpec) -> int:
    if spec.source == "torchvision":
        return 224
    cfg = _timm_cfg(spec.weights)
    return (cfg.get("test_input_size") or cfg["input_size"])[-1]


def normalisation(spec: ModelSpec):
    """(mean, std, interpolation) of the checkpoint, for the training transform [GAP G19]."""
    if spec.source == "torchvision":
        t = _tv_weights(spec.weights).transforms()
        return tuple(t.mean), tuple(t.std), t.interpolation
    cfg = _timm_cfg(spec.weights)
    return tuple(cfg["mean"]), tuple(cfg["std"]), _interpolation(cfg["interpolation"])


# ----------------------------------------------------------------------------------------------
# G9 candidates


def g9_candidates() -> list[str]:
    """LAION-2B CLIP ViT-B/16 classifiers with an ImageNet-1K head [USER 2026-12-02: G9 rule]
    [LIB timm==1.0.31: list_pretrained, get_pretrained_cfg]."""
    import timm

    tags = timm.list_pretrained("vit_base_patch16_clip_*")
    keep = []
    for tag in tags:
        pretrained_tag = tag.split(".", 1)[1] if "." in tag else ""
        if "laion2b" in pretrained_tag and _timm_cfg(tag).get("num_classes") == 1000:
            keep.append(tag)
    return sorted(keep)


def candidate_spec(tag: str) -> ModelSpec:
    return get_spec(VIT_KEY, vit_tag=tag)
