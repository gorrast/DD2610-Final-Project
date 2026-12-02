"""Reference values of the two base models, read off the paper's App. G figures by eye.

They are approximate (about +/- 1 unit in the last digit shown) and are only used for the
comparison table and for the G9 rule. Units follow the figures: accuracy, ECE, AUROC, SAC@98 in %;
NLL x 10; Brier x 1e5; AURC x 100 [P App. G footers][I4].
"""

from __future__ import annotations

# [P Fig. 11] ViT-B (CLIP, LAION-2B) base model; [P Fig. 14] ConvNeXt-Base base model
BASE_REFERENCE = {
    ("convnext_base", "imagenet"): {"acc": 84.1, "nll": 6.6, "ece": 3.9, "brier": 24.0, "auroc": 85.4, "aurc": 4.75, "sac98": 17.0},
    ("convnext_base", "imagenetv2"): {"acc": 73.6, "nll": 12.3, "ece": 9.8, "brier": 39.2, "auroc": 82.6, "aurc": 10.7, "sac98": 0.0},
    ("convnext_base", "caltech256"): {"acc": 93.5, "nll": 2.55, "ece": 1.0, "brier": 37.5, "auroc": 93.8, "aurc": 0.70, "sac98": 88.9},
    ("vit_b16_clip", "imagenet"): {"acc": 86.2, "nll": 5.45, "ece": 3.3, "brier": 20.6, "auroc": 86.4, "aurc": 3.77, "sac98": 52.5},
    ("vit_b16_clip", "imagenetv2"): {"acc": 76.3, "nll": 10.45, "ece": 8.2, "brier": 35.0, "auroc": 84.3, "aurc": 8.5, "sac98": 0.0},
    ("vit_b16_clip", "caltech256"): {"acc": 95.3, "nll": 2.07, "ece": 1.15, "brier": 27.3, "auroc": 93.1, "aurc": 0.54, "sac98": 94.8},
}

# Display scale of each metric as plotted in the paper (value as a fraction x scale)
DISPLAY_SCALE = {"acc": 100.0, "auroc": 100.0, "aurc": 100.0, "sac98": 100.0, "ece": 100.0, "nll": 10.0, "brier": 1e5}

G9_TARGET_ACC = 86.2  # [P Fig. 11] ViT-B base line on ImageNet, in % [USER 2026-12-02: G9 rule]

# ConvNeXt-Base facts stated in the text [P §3.1]
CONVNEXT_B_STATED = {"acc": 84.1, "gflops": 15.0, "params_m": 89.0}
RESNET50_STATED_GFLOPS = 4.1  # [P Tab. 2] ResNet-50 GFLOPs
