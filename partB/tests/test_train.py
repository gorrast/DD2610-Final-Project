import math

import pytest
import torch
from torch import nn

from duos import train as T
from duos.env import read_json


def test_lr_schedule_values():
    base = 1.0
    assert T.lr_at(0, base, total_steps=10, warmup_steps=2) == 0.5
    assert T.lr_at(1, base, 10, 2) == 1.0
    assert T.lr_at(2, base, 10, 2) == 1.0  # cosine starts at the peak
    assert T.lr_at(9, base, 10, 2) == pytest.approx(0.5 * (1 + math.cos(math.pi * 7 / 8)))
    assert T.lr_at(0, base, 8, 0) == 1.0  # LP: no warm-up
    assert T.lr_at(4, base, 8, 0) == pytest.approx(0.5)
    values = [T.lr_at(s, base, 100, 10) for s in range(100)]
    assert max(values) == 1.0 and min(values) > 0
    assert all(a <= b for a, b in zip(values[:10], values[1:11]))  # warm-up rises
    assert all(a >= b for a, b in zip(values[10:], values[11:]))  # then decays


def test_selection_order():
    a = {"val_acc": 0.9, "val_nll": 0.5}
    assert T.better(a, None)
    assert T.better({"val_acc": 0.91, "val_nll": 9.0}, a)
    assert T.better({"val_acc": 0.9, "val_nll": 0.4}, a)
    assert not T.better({"val_acc": 0.9, "val_nll": 0.5}, a)
    res = [{"best": {"val_acc": 0.8, "val_nll": 1}}, {"best": None}, {"best": {"val_acc": 0.85, "val_nll": 2}}]
    assert T.select_trial(res) is res[2]


def test_steps_drop_last():
    assert T.steps_per_epoch(21425, 128) == 167
    assert T.steps_per_epoch(21425, 32) == 669
    with pytest.raises(ValueError):
        T.steps_per_epoch(10, 32)


class TinyNet(nn.Module):
    def __init__(self, norm="ln", dropout=0.0):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4) if norm == "bn" else nn.GroupNorm(1, 4)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        x = torch.relu(self.norm(self.conv(x))).mean((2, 3))
        return self.fc(self.drop(x))


def test_accumulated_gradient_equals_full_batch():
    torch.manual_seed(0)
    model = TinyNet()
    x, y = torch.randn(16, 3, 8, 8), torch.randint(0, 3, (16,))
    cfg = T.TrialConfig("ft", 1e-3, 1, 0, batch=16, micro_batch=4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    for i in range(4):
        T.train_step_micro(model, x[4 * i:4 * i + 4], y[4 * i:4 * i + 4], cfg, None, scaler, "cpu")
    acc = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    nn.functional.cross_entropy(model(x), y).backward()
    for a, p in zip(acc, model.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-6)


def test_linear_probe_learns_and_returns_best_head():
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(4, 16, generator=g) * 3
    y = torch.randint(0, 4, (512,), generator=g)
    x = centers[y] + torch.randn(512, 16, generator=g)
    cfg = T.TrialConfig("lp", 5e-2, epochs=10, warmup_epochs=0, batch=64, micro_batch=64)
    res, state = T.train_linear_probe(x[:400], y[:400], x[400:], y[400:], cfg, 4, torch.device("cpu"))
    assert res["best"]["val_acc"] > 0.9 and len(res["history"]) == 10
    assert state["weight"].shape == (4, 16)
    head = nn.Linear(16, 4)
    head.load_state_dict(state)
    with torch.no_grad():
        acc = (head(x[400:]).argmax(1) == y[400:]).float().mean().item()
    assert acc == pytest.approx(res["best"]["val_acc"])


class NoisyImages(torch.utils.data.Dataset):
    """Tensor 'images' with random augmentation drawn from the torch RNG."""

    def __init__(self, n=40, poison=False):
        g = torch.Generator().manual_seed(1)
        self.x = torch.randn(n, 3, 8, 8, generator=g)
        self.y = torch.randint(0, 3, (n,), generator=g)
        self.poison = poison

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i] + 0.1 * torch.randn(3, 8, 8)
        if self.poison:
            x = x * float("nan")
        return x, int(self.y[i])


def _factory():
    return TinyNet(norm="bn", dropout=0.3)


def _cfg(**kw):
    base = dict(phase="ft", lr=1e-2, epochs=4, warmup_epochs=1, batch=8, micro_batch=4)
    base.update(kw)
    return T.TrialConfig(**base)


def test_resumed_trial_equals_uninterrupted(tmp_path):
    cpu = torch.device("cpu")
    train, val = NoisyImages(40), NoisyImages(12)
    full = T.run_ft_trial(_factory, train, val, _cfg(), tmp_path / "a", cpu, num_workers=0)
    part = T.run_ft_trial(_factory, train, val, _cfg(), tmp_path / "b", cpu, num_workers=0, stop_after_epochs=2)
    assert part == {"status": "interrupted", "epoch": 2}
    assert (tmp_path / "b" / "last.pt").exists()
    resumed = T.run_ft_trial(_factory, train, val, _cfg(), tmp_path / "b", cpu, num_workers=0)
    keys = ("epoch", "train_loss", "val_acc", "val_nll", "lr_last")  # timings differ, the rest must not
    assert [{k: h[k] for k in keys} for h in full["history"]] == [{k: h[k] for k in keys} for h in resumed["history"]]
    a = torch.load(tmp_path / "a" / "best.pt", weights_only=True)
    b = torch.load(tmp_path / "b" / "best.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not (tmp_path / "b" / "last.pt").exists()
    assert read_json(tmp_path / "b" / "result.json")["status"] == "finished"
    # a finished trial is skipped
    again = T.run_ft_trial(_factory, train, val, _cfg(), tmp_path / "b", cpu, num_workers=0)
    assert again == read_json(tmp_path / "b" / "result.json")


def test_trial_uses_accumulation_and_bf16_autocast_on_cpu(tmp_path):
    res = T.run_ft_trial(_factory, NoisyImages(40), NoisyImages(12), _cfg(epochs=1, warmup_epochs=0,
                         precision="bf16"), tmp_path, torch.device("cpu"), num_workers=0)
    assert res["status"] == "finished" and res["steps_per_epoch"] == 5
    assert res["autocast_dtype"] == "torch.bfloat16"


def test_diverged_trial_is_recorded(tmp_path):
    res = T.run_ft_trial(_factory, NoisyImages(40, poison=True), NoisyImages(12), _cfg(), tmp_path,
                         torch.device("cpu"), num_workers=0)
    assert res["status"] == "diverged" and res["diverged_epoch"] == 1 and res["best"] is None
    assert res["checkpoint"] is None


def _bn_states(model):
    return {k: v.clone() for k, v in model.state_dict().items() if "running" in k}


def test_checkpointing_with_frozen_bn_equals_plain_step():
    import timm

    torch.manual_seed(0)
    plain = timm.create_model("resnet10t", pretrained=False, num_classes=3).train()
    ckpt = timm.create_model("resnet10t", pretrained=False, num_classes=3).train()
    naive = timm.create_model("resnet10t", pretrained=False, num_classes=3).train()
    ckpt.load_state_dict(plain.state_dict())
    naive.load_state_dict(plain.state_dict())
    x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 3, (8,))
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    T.train_step_micro(plain, x, y, T.TrialConfig("ft", 1e-3, 1, 0, 8, 8), None, scaler, "cpu")
    T.enable_grad_checkpointing(ckpt)
    T.train_step_micro(ckpt, x, y, T.TrialConfig("ft", 1e-3, 1, 0, 8, 8, grad_checkpointing=True), None, scaler, "cpu")
    naive.set_grad_checkpointing(True)  # checkpointing without freezing the running statistics
    T.train_step_micro(naive, x, y, T.TrialConfig("ft", 1e-3, 1, 0, 8, 8), None, scaler, "cpu")
    for (name, a), b in zip(plain.named_parameters(), ckpt.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-5, rtol=1e-4), name
    ref, got, bad = _bn_states(plain), _bn_states(ckpt), _bn_states(naive)
    assert all(torch.allclose(ref[k], got[k], atol=1e-6) for k in ref)
    assert not all(torch.allclose(ref[k], bad[k], atol=1e-6) for k in ref)  # the freeze is needed
    assert all(m.momentum == 0.1 for m in ckpt.modules() if isinstance(m, nn.BatchNorm2d))


def test_lpft_existing_describes_reusable_runs(tmp_path):
    from duos import pipeline as P
    from duos.env import write_json

    root = tmp_path / "run"
    assert P.lpft_existing("resnet18", run_root=root) == []
    (root / "features").mkdir(parents=True)
    torch.save({"n": 1}, root / "features" / "train.pt")
    write_json(root / "lp" / "lr_0.0014" / "result.json", {"status": "finished"})
    (root / "ft" / "lr_3.7e-05").mkdir(parents=True)
    torch.save({"state": {"epoch": 5}}, root / "ft" / "lr_3.7e-05" / "last.pt")
    found = P.lpft_existing("resnet18", run_root=root)
    assert found == ["cached features (train)", "LP lr_0.0014: finished (skipped)",
                     "FT lr_3.7e-05: interrupted after epoch 5 (resumed)"]
