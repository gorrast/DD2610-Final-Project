import numpy as np
import pytest
import torch
from torch import nn

from duos import flops as Fl
from duos import inference as I


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.fc = nn.Linear(8 * 8 * 8, 4, bias=False)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).flatten(1))


def test_fvcore_counts_multiply_adds_like_a_hand_count():
    fc = Fl.count_flops(ToyNet(), resolution=8)
    conv = 8 * 8 * 8 * (3 * 3 * 3)  # output positions x output channels x kernel volume
    linear = 512 * 4
    assert fc.total == conv + linear == 15872
    assert fc.num_classes == 4


def test_vit_attention_is_counted_with_fused_attention_off():
    import timm
    import timm.layers.config as tcfg

    before = tcfg._USE_FUSED_ATTN
    with Fl.timm_fused_attention_disabled():
        model = timm.create_model("vit_tiny_patch16_224", pretrained=False)
        assert all(not m.fused_attn for m in model.modules() if hasattr(m, "fused_attn"))
    assert tcfg._USE_FUSED_ATTN == before
    fc = Fl.count_flops(model)
    assert "matmul" in fc.by_operator  # q @ k^T and attn @ v are visible
    # attention matmuls of ViT-Ti/16: 12 blocks x 2 x (197 x 197 x 192)
    assert fc.by_operator["matmul"] == 12 * 2 * 197 * 197 * 192


def test_flops_balance():
    assert Fl.flops_balance(1.8, 15.0) == pytest.approx(0.12)


def test_logits_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 3)).astype(np.float32)
    labels = np.array([0, 2, 1, 1, 0])
    rel = [f"a/{i}.jpg" for i in range(5)]
    path = tmp_path / "x" / "test.npz"
    I.save_logits(path, logits, labels, rel, {"model": "m"})
    back = I.load_logits(path)
    assert back.logits.dtype == np.float32 and np.array_equal(back.logits, logits)
    assert np.array_equal(back.labels, labels) and back.relpaths.tolist() == rel
    assert back.meta["model"] == "m" and back.meta["n"] == 5 and len(back.meta["sha256"]) == 64
    sub = back.subset(np.array([True, False, True, False, False]))
    assert sub.relpaths.tolist() == ["a/0.jpg", "a/2.jpg"]


def test_compute_logits_is_fp32_and_ordered():
    torch.manual_seed(0)
    model = ToyNet()
    x = torch.randn(10, 3, 8, 8)
    y = torch.arange(10) % 4
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=3)
    logits, labels = I.compute_logits(model, loader, torch.device("cpu"))
    with torch.no_grad():
        ref = model(x).numpy()
    assert logits.dtype == np.float32 and np.allclose(logits, ref, atol=1e-6)
    assert labels.tolist() == y.tolist()
