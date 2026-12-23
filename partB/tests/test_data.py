import numpy as np
import pytest
import torch
from PIL import Image

from duos import data as D


def make_tree(root, folders, files_per_folder=2, extra=None):
    for folder in folders:
        (root / folder).mkdir(parents=True)
        for i in range(files_per_folder):
            Image.new("RGB", (40, 30), color=(i * 40, 10, 200)).save(root / folder / f"img{i}.jpg")
    for rel in extra or []:
        (root / rel).write_bytes(b"not an image")
    return root


def test_v2_labels_use_the_folder_number_not_its_sorted_position(tmp_path):
    root = make_tree(tmp_path / "v2", ["0", "1", "10", "2"], files_per_folder=1)
    listing = D.list_images("imagenetv2", root)
    assert listing.relpaths == ["0/img0.jpg", "1/img0.jpg", "10/img0.jpg", "2/img0.jpg"]
    assert listing.labels.tolist() == [0, 1, 10, 2]


def test_caltech_labels_and_non_images(tmp_path):
    root = make_tree(tmp_path / "caltech", ["001.ak47", "002.american-flag", "257.clutter"],
                     extra=["002.american-flag/greg"])
    listing = D.list_images("caltech256", root)
    assert len(listing.relpaths) == 6
    assert listing.skipped == ["002.american-flag/greg"]
    labels = dict(zip(listing.relpaths, listing.labels.tolist()))
    assert labels["001.ak47/img0.jpg"] == 0
    assert labels["257.clutter/img1.jpg"] == 256


def test_imagenet_labels_are_folder_indices(tmp_path):
    root = make_tree(tmp_path / "imagenet", ["000", "001", "999"], files_per_folder=1)
    assert D.list_images("imagenet", root).labels.tolist() == [0, 1, 999]


def test_label_out_of_range_is_an_error(tmp_path):
    root = make_tree(tmp_path / "v2", ["1000"], files_per_folder=1)
    with pytest.raises(ValueError):
        D.list_images("imagenetv2", root)


def test_caltech_split_is_deterministic_disjoint_and_sized():
    paths = [f"{c:03d}.x/{i}.jpg" for c in range(1, 11) for i in range(100)]
    a = D.make_caltech_split(paths)
    b = D.make_caltech_split(list(reversed(paths)))  # input order must not matter
    assert a == b
    counts = {s: sum(v == s for v in a.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 700, "val": 150, "test": 150}
    assert set(a) == set(paths)


def test_real_caltech_sizes():
    paths = [f"x/{i}.jpg" for i in range(30607)]
    split = D.make_caltech_split(paths)
    counts = {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 21425, "val": 4591, "test": 4591}  # [GAP G15]


def test_imagenet_calibration_subset():
    paths = [f"{c:03d}/{i}.JPEG" for c in range(100) for i in range(50)]
    calib = D.make_imagenet_calibration(paths, n_calibration=250)
    assert len(calib) == len(set(calib)) == 250
    assert calib == D.make_imagenet_calibration(list(reversed(paths)), n_calibration=250)
    assert set(calib) <= set(paths)


def test_write_and_load_splits(tmp_path):
    inet = make_tree(tmp_path / "inet", [f"{i:03d}" for i in range(10)], files_per_folder=300)
    cal = make_tree(tmp_path / "cal", ["001.a", "002.b", "257.clutter"], files_per_folder=20)
    li, lc = D.list_images("imagenet", inet), D.list_images("caltech256", cal)
    meta = D.write_splits(li, lc, tmp_path / "splits")
    calib = D.load_imagenet_calibration(tmp_path / "splits" / "imagenet_val_calib.txt")
    assert len(calib) == 2500 and meta["imagenet"]["n_test"] == 500
    parts = D.load_caltech_split(tmp_path / "splits" / "caltech256.csv")
    all_paths = parts["train"].relpaths + parts["val"].relpaths + parts["test"].relpaths
    assert sorted(all_paths) == lc.relpaths
    assert meta["caltech256"]["counts"] == {"train": 42, "val": 9, "test": 9}
    labels = dict(zip(lc.relpaths, lc.labels.tolist()))
    assert [labels[p] for p in parts["val"].relpaths] == parts["val"].labels.tolist()


def test_epoch_sampler():
    s = D.EpochSampler(n=10, samples_per_epoch=8, seed=0)
    s.set_epoch(0)
    e0 = list(s)
    s.set_epoch(1)
    e1 = list(s)
    s.set_epoch(0)
    assert list(s) == e0 and len(e0) == 8 == len(set(e0))
    assert all(0 <= k < 10 for k in e0) and all(10 <= k < 20 for k in e1)
    assert [k - 10 for k in e1] != e0


class RandomJitter(torch.utils.data.Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, i):
        return torch.rand(3) + i, i


def test_seeded_augmentation_is_order_independent_and_keeps_global_rng():
    ds = D.SeededAugmentDataset(RandomJitter(), seed=0)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    a = [ds[k][0] for k in (0, 1, 7)]
    b = [ds[k][0] for k in (7, 1, 0)][::-1]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(ds[0][0], ds[5][0])  # same image, next epoch: new augmentation
    assert torch.equal(torch.get_rng_state(), before)


def test_image_list_dataset_and_train_transform(tmp_path):
    root = make_tree(tmp_path / "c", ["001.a"], files_per_folder=2)
    tf = D.train_transform((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), interpolation=D_interp())
    ds = D.SeededAugmentDataset(D.ImageListDataset(root, ["001.a/img0.jpg", "001.a/img1.jpg"], [0, 0], tf), seed=0)
    x, y = ds[1]
    assert x.shape == (3, 224, 224) and y == 0
    assert torch.equal(ds[1][0], x)


def D_interp():
    from torchvision.transforms import InterpolationMode

    return InterpolationMode.BILINEAR


def test_cli_refuses_full_lpft_without_final(capsys):
    import pytest

    from duos import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["lpft", "--models", "resnet18"])
    assert exc.value.code == 2 and "01_lpft.ipynb" in capsys.readouterr().err
