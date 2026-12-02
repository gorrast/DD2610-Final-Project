import pytest
import torch

from duos import models as M
from duos.env import write_json

G9_TAGS = [
    "vit_base_patch16_clip_224.laion2b_ft_in12k_in1k",
    "vit_base_patch16_clip_224.laion2b_ft_in1k",
    "vit_base_patch16_clip_384.laion2b_ft_in12k_in1k",
    "vit_base_patch16_clip_384.laion2b_ft_in1k",
]


def arch_specs():
    specs = [M._REGISTRY[k] for k in M.ALL_MODELS if k != M.VIT_KEY]
    specs += [M.candidate_spec(t) for t in G9_TAGS]
    return specs


def test_g9_candidates():
    assert M.g9_candidates() == G9_TAGS


@pytest.mark.parametrize("spec", arch_specs(), ids=lambda s: s.weights)
def test_head_of_features_equals_forward(spec):
    torch.manual_seed(0)
    model = M.build_model(spec, num_classes=257, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        full = model(x)
        feats = M.FeatureExtractor(model, spec)(x)
        via_head = M.get_head(model, spec)(feats)
    assert full.shape == (2, 257)
    assert feats.shape == (2, M.get_head(model, spec).in_features)
    assert torch.allclose(full, via_head, atol=1e-5, rtol=1e-5)


def test_head_reset_is_seeded_and_sized():
    spec = M._REGISTRY["resnet18"]
    a = M.build_model(spec, num_classes=257, pretrained=False, head_seed=0)
    b = M.build_model(spec, num_classes=257, pretrained=False, head_seed=0)
    c = M.build_model(spec, num_classes=257, pretrained=False, head_seed=1)
    ha, hb, hc = (M.get_head(m, spec) for m in (a, b, c))
    assert ha.out_features == 257
    assert torch.equal(ha.weight, hb.weight) and not torch.equal(ha.weight, hc.weight)


@pytest.mark.parametrize("spec", arch_specs(), ids=lambda s: s.weights)
def test_eval_transform_gives_224(spec):
    from PIL import Image

    x = M.eval_transform(spec)(Image.new("RGB", (500, 375)))
    assert x.shape == (3, 224, 224)


def test_timm_transform_details():
    t = M.eval_transform(M._REGISTRY["resnet10t"])  # crop 0.95 belongs to its 224 test size
    assert "size=235" in repr(t) and "bicubic" in repr(t)  # floor(224 / 0.95) = 235
    assert M.native_resolution(M._REGISTRY["resnet200d"]) == 320
    assert M.native_resolution(M.candidate_spec(G9_TAGS[2])) == 384


def test_spec_needs_batch_plan_and_g9(isolated_dirs):
    with pytest.raises(FileNotFoundError):
        M.get_spec("resnet50")
    with pytest.raises(FileNotFoundError):
        M.get_spec(M.VIT_KEY)
    write_json(M.batch_plan_path(), {"resnet50": {"batch": 32}, "resnet101": {"batch": 128, "channels_last": True}})
    write_json(M.g9_choice_path(), {"chosen": G9_TAGS[1], "runner_up": G9_TAGS[0]})
    r50, r101 = M.get_spec("resnet50"), M.get_spec("resnet101")
    assert r50.batch == 32 and r50.ft_lrs == M.RESNET_FT_GRID_HALF and r50.lp_lrs == M.LP_GRID_HALF
    assert r101.batch == 128 and r101.ft_lrs == M.RESNET_FT_GRID and r101.lp_lrs == M.LP_GRID
    assert M.layout_channels_last("resnet101") and not M.layout_channels_last("resnet50")
    vit = M.get_spec(M.VIT_KEY)
    assert vit.weights == G9_TAGS[1] and vit.micro_batch == 64 and vit.precision == "bf16"
    assert M.get_spec(M.VIT_RUNNER_UP_KEY).weights == G9_TAGS[0]


def test_registry_matches_group_decisions():
    r = M._REGISTRY
    assert r["convnext_base"].micro_batch == 32 and r["convnext_base"].ft_lrs == M.CONVNEXT_FT_GRID
    assert r[M.VIT_KEY].micro_batch == 64 and r[M.VIT_KEY].ft_lrs == M.VIT_FT_GRID
    for k in ("resnet10t", "resnet18"):
        assert r[k].batch == 128 and r[k].precision == "fp32" and r[k].ft_lrs == M.RESNET_FT_GRID
    for k in ("resnet152", "resnet200d"):
        assert r[k].batch == 32 and r[k].ft_lrs == M.RESNET_FT_GRID_HALF and r[k].lp_lrs == M.LP_GRID_HALF
    assert len(M.BASES) == 2 and len(M.SIDEKICKS) == 6
