"""Dataset listings, labels, splits, PyTorch datasets and the training transform.

Everything here is picklable (no lambdas, top-level classes) because Windows DataLoader workers are
spawned and receive the dataset by pickling [PRIOR][GAP G21].
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from .env import dataset_dir, get_logger, read_json, splits_dir, write_json

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
NUM_CLASSES = {"caltech256": 257, "imagenet": 1000, "imagenetv2": 1000}  # [P App. A.3]

IMAGENET_CALIBRATION_SIZE = 2500  # [USER 2026-12-02] 5% of the 50,000 validation images
CALTECH_FRACTIONS = (0.70, 0.15, 0.15)  # [USER 2026-12-02] train / validation / test
SPLIT_SEED = 0  # [GAP G13, G15]


# ----------------------------------------------------------------------------------------------
# Labels and listings


def caltech_label(folder: str) -> int:
    """`001.ak47` -> 0, ..., `257.clutter` -> 256: 256 object classes plus clutter [P App. A.3]."""
    return int(folder.split(".", 1)[0]) - 1


def index_label(folder: str) -> int:
    """ImageNet folders `000`...`999` and V2 folders `0`...`999` are named by label index
    [USER 2026-12-02]. The integer value is used, never the lexicographic position, so the V2
    folder `10` is label 10 even though it sorts before `2`."""
    return int(folder)


LABEL_FUNCTIONS = {"caltech256": caltech_label, "imagenet": index_label, "imagenetv2": index_label}


@dataclass
class Listing:
    dataset: str
    root: Path
    relpaths: list[str]
    labels: np.ndarray
    skipped: list[str] = field(default_factory=list)

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES[self.dataset]

    def digest(self) -> str:
        """SHA-256 of the sorted (path, label) list: identifies the exact file set."""
        h = hashlib.sha256()
        for rel, lab in zip(self.relpaths, self.labels):
            h.update(f"{rel}\t{int(lab)}\n".encode("utf-8"))
        return h.hexdigest()


def list_images(dataset: str, root: Path | None = None) -> Listing:
    """All images of a dataset, sorted by relative path `<class folder>/<file>`.

    Only files directly inside the class folders with an image extension are used; anything else
    is reported in `skipped` (Caltech 256 has one file without an extension) [GAP G15].
    """
    root = Path(root) if root is not None else dataset_dir(dataset)
    label_fn = LABEL_FUNCTIONS[dataset]
    relpaths: list[str] = []
    labels: list[int] = []
    skipped: list[str] = []
    with os.scandir(root) as top:
        class_dirs = sorted((e.name for e in top if e.is_dir()))
    for folder in class_dirs:
        label = label_fn(folder)
        if not 0 <= label < NUM_CLASSES[dataset]:
            raise ValueError(f"{dataset}: folder {folder!r} gives label {label} out of range")
        with os.scandir(root / folder) as entries:
            names = sorted(e.name for e in entries)
        for name in names:
            path = root / folder / name
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                relpaths.append(f"{folder}/{name}")
                labels.append(label)
            else:
                skipped.append(f"{folder}/{name}")
    order = np.argsort(np.array(relpaths, dtype=object), kind="stable")
    relpaths = [relpaths[i] for i in order]
    labels_arr = np.asarray(labels, dtype=np.int64)[order]
    return Listing(dataset, root, relpaths, labels_arr, skipped)


# ----------------------------------------------------------------------------------------------
# Splits


def make_imagenet_calibration(relpaths: list[str], n_calibration: int = IMAGENET_CALIBRATION_SIZE,
                              seed: int = SPLIT_SEED) -> list[str]:
    """Uniform random calibration subset of the ImageNet validation images [GAP G13];
    the remaining images are the test set [USER 2026-12-02]."""
    ordered = sorted(relpaths)
    perm = np.random.default_rng(seed).permutation(len(ordered))
    return sorted(ordered[i] for i in perm[:n_calibration])


def make_caltech_split(relpaths: list[str], fractions=CALTECH_FRACTIONS, seed: int = SPLIT_SEED) -> dict[str, str]:
    """Uniform random train / validation / test assignment [USER 2026-12-02: 70/15/15][GAP G15].

    Validation and test get round(fraction * n) images each; training gets the rest.
    """
    ordered = sorted(relpaths)
    n = len(ordered)
    n_val = int(round(fractions[1] * n))
    n_test = int(round(fractions[2] * n))
    perm = np.random.default_rng(seed).permutation(n)
    assignment = {}
    for rank, i in enumerate(perm):
        if rank < n_val:
            assignment[ordered[i]] = "val"
        elif rank < n_val + n_test:
            assignment[ordered[i]] = "test"
        else:
            assignment[ordered[i]] = "train"
    return assignment


def write_splits(imagenet: Listing | None, caltech: Listing | None, out_dir: Path | None = None) -> dict:
    """Create and save the committed split files; returns the metadata written to meta.json."""
    out_dir = Path(out_dir) if out_dir is not None else splits_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    if imagenet is not None:
        calib = make_imagenet_calibration(imagenet.relpaths)
        (out_dir / "imagenet_val_calib.txt").write_text("\n".join(calib) + "\n", encoding="utf-8")
        meta["imagenet"] = {
            "n_images": len(imagenet.relpaths), "n_calibration": len(calib),
            "n_test": len(imagenet.relpaths) - len(calib), "seed": SPLIT_SEED,
            "rule": "uniform random calibration subset [GAP G13]; sizes [USER 2026-12-02]",
            "listing_sha256": imagenet.digest(), "skipped_files": imagenet.skipped,
        }
    if caltech is not None:
        assignment = make_caltech_split(caltech.relpaths)
        lines = ["relpath,label,split"]
        lines += [f"{rel},{int(lab)},{assignment[rel]}" for rel, lab in zip(caltech.relpaths, caltech.labels)]
        (out_dir / "caltech256.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts = {s: sum(1 for v in assignment.values() if v == s) for s in ("train", "val", "test")}
        meta["caltech256"] = {
            "n_images": len(caltech.relpaths), "counts": counts, "seed": SPLIT_SEED,
            "fractions": list(CALTECH_FRACTIONS),
            "rule": "uniform random [GAP G15]; fractions [USER 2026-12-02]",
            "listing_sha256": caltech.digest(), "skipped_files": caltech.skipped,
        }
    write_json(meta_path, meta)
    return meta


def load_imagenet_calibration(path: Path | None = None) -> set[str]:
    path = Path(path) if path is not None else splits_dir() / "imagenet_val_calib.txt"
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


@dataclass
class SplitPart:
    relpaths: list[str]
    labels: np.ndarray


def load_caltech_split(path: Path | None = None) -> dict[str, SplitPart]:
    path = Path(path) if path is not None else splits_dir() / "caltech256.csv"
    parts: dict[str, tuple[list[str], list[int]]] = {"train": ([], []), "val": ([], []), "test": ([], [])}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "relpath,label,split":
        raise ValueError(f"unexpected header in {path}")
    for line in lines[1:]:
        if not line:
            continue
        rel, lab, split = line.rsplit(",", 2)
        parts[split][0].append(rel)
        parts[split][1].append(int(lab))
    return {k: SplitPart(v[0], np.asarray(v[1], dtype=np.int64)) for k, v in parts.items()}


def check_listing_matches(listing: Listing, dataset_key: str, meta_path: Path | None = None) -> None:
    """Warn if the local files differ from those the committed split was made from."""
    meta_path = Path(meta_path) if meta_path is not None else splits_dir() / "meta.json"
    if not meta_path.exists():
        return
    expected = read_json(meta_path).get(dataset_key, {}).get("listing_sha256")
    if expected and expected != listing.digest():
        get_logger().warning(
            "%s: the image files differ from those the committed split was made from "
            "(listing hash mismatch); results may not be comparable", dataset_key)


# ----------------------------------------------------------------------------------------------
# Datasets


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class ImageListDataset(Dataset):
    """Images given by relative paths below `root`, with integer labels."""

    def __init__(self, root: Path, relpaths: list[str], labels, transform=None):
        self.root = Path(root)
        self.relpaths = list(relpaths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        if len(self.relpaths) != len(self.labels):
            raise ValueError("relpaths and labels differ in length")

    def __len__(self) -> int:
        return len(self.relpaths)

    def __getitem__(self, index: int):
        img = load_rgb(self.root / self.relpaths[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index])


class SeededAugmentDataset(Dataset):
    """Training view of a dataset whose random augmentation is seeded per (epoch, sample).

    The sampler passes keys `epoch * n + index`. The torch CPU generator is re-seeded from
    (seed, epoch, index) inside a forked RNG state, so a sample's augmentation does not depend on
    which worker loads it, and a resumed trial sees the same augmentations [GAP G22].
    """

    def __init__(self, base: ImageListDataset, seed: int):
        self.base = base
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, key: int):
        epoch, index = divmod(int(key), len(self.base))
        state = np.random.SeedSequence([self.seed, epoch, index]).generate_state(2, dtype=np.uint32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((int(state[0]) << 32) | int(state[1]))
            return self.base[index]


class EpochSampler(Sampler[int]):
    """Per-epoch random order seeded by (seed, epoch), truncated to whole optimizer steps.

    Yields keys `epoch * n + index` for `SeededAugmentDataset`. Truncation drops the last
    incomplete batch of each epoch [GAP G21].
    """

    def __init__(self, n: int, samples_per_epoch: int, seed: int):
        if samples_per_epoch > n:
            raise ValueError("samples_per_epoch exceeds dataset size")
        self.n = n
        self.samples_per_epoch = samples_per_epoch
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def permutation(self, epoch: int) -> torch.Tensor:
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + epoch)
        return torch.randperm(self.n, generator=g)[: self.samples_per_epoch]

    def __iter__(self):
        perm = self.permutation(self.epoch)
        return iter((perm + self.epoch * self.n).tolist())

    def __len__(self) -> int:
        return self.samples_per_epoch


def default_num_workers() -> int:
    env = os.environ.get("DUOS_NUM_WORKERS")
    if env is not None:
        return int(env)
    cpus = os.cpu_count() or 2
    return cpus if cpus <= 4 else min(12, cpus - 2)


def make_loader(dataset: Dataset, batch_size: int, sampler: Sampler | None = None, shuffle: bool = False,
                num_workers: int | None = None, drop_last: bool = False, persistent: bool = True,
                generator: torch.Generator | None = None) -> DataLoader:
    workers = default_num_workers() if num_workers is None else num_workers
    kwargs = {}
    if workers > 0:
        kwargs.update(persistent_workers=persistent, prefetch_factor=4)
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=shuffle if sampler is None else False,
        num_workers=workers, drop_last=drop_last, pin_memory=torch.cuda.is_available(), generator=generator,
        **kwargs,
    )


# ----------------------------------------------------------------------------------------------
# Training transform


def train_transform(mean, std, interpolation, size: int = 224):
    """FT augmentation [GAP G19]: random-resized crop and horizontal flip with torchvision defaults,
    then RandAugment with its defaults [P App. A.2: RandAugment in the FT phase]
    [LIB torchvision==0.29.1: RandAugment, RandomResizedCrop], then the checkpoint's normalisation."""
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(size, interpolation=interpolation),  # [GAP G19] [LIB L9]
        T.RandomHorizontalFlip(),  # [GAP G19]
        T.RandAugment(),  # [P App. A.2] [LIB L9] defaults: 2 ops, magnitude 9
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
