"""Stage functions shared by the command line (`python -m duos ...`) and the notebooks.

Every stage is resumable: finished work is detected from its output files and skipped, so a stage
can be rerun after an interruption, and outputs copied in from another environment are reused.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import models as M
from .env import (artifacts_dir, configs_dir, dataset_dir, get_logger, read_json, results_dir, run_metadata,
                  splits_dir, write_json)
from .flops import count_model
from .gpu import cap_gpu_memory, query_gpus, wait_for_idle_gpu
from .inference import compute_logits, load_logits, logits_path, run_and_save
from .paper_reference import G9_TARGET_ACC
from .train import (FT_EPOCHS, FT_WARMUP_EPOCHS, LP_EPOCHS, LP_WARMUP_EPOCHS, SEED, TrialConfig, extract_features,
                    measure_train_step, run_ft_trial, select_trial, train_linear_probe)

EXPECTED_COUNTS = {"imagenet": 50_000, "imagenetv2": 10_000, "caltech256": 30_607}  # [P App. A.3][USER 2026-12-02]
INFERENCE_BATCH = 128


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gpu_setup(wait: bool = True) -> torch.device:
    """Wait for an idle GPU [USER 2026-12-02], then enable cuDNN autotuning (speed only)."""
    device = get_device()
    if device.type == "cuda":
        if wait:
            wait_for_idle_gpu()
        cap_gpu_memory(device)  # fail with an out-of-memory error rather than spill into system memory
        torch.backends.cudnn.benchmark = True
    return device


def _write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------------------------
# Splits


def stage_splits() -> dict:
    """List the three datasets and write the committed split files [GAP G13, G15]."""
    log = get_logger()
    listings = {name: D.list_images(name) for name in ("imagenet", "imagenetv2", "caltech256")}
    for name, listing in listings.items():
        log.info("%s: %d images, %d other files skipped", name, len(listing.relpaths), len(listing.skipped))
        if len(listing.relpaths) != EXPECTED_COUNTS[name]:
            log.warning("%s: expected %d images, found %d", name, EXPECTED_COUNTS[name], len(listing.relpaths))
    meta = D.write_splits(listings["imagenet"], listings["caltech256"])
    v2 = listings["imagenetv2"]
    meta["imagenetv2"] = {"n_images": len(v2.relpaths), "split": "all images are test images [USER 2026-12-02]",
                          "listing_sha256": v2.digest(), "skipped_files": v2.skipped}
    write_json(splits_dir() / "meta.json", meta)
    return meta


def imagenet_parts(listing: D.Listing) -> dict[str, D.SplitPart]:
    calib = D.load_imagenet_calibration()
    mask = np.array([rel in calib for rel in listing.relpaths])
    if mask.sum() != len(calib):
        raise RuntimeError("some calibration images are missing from the ImageNet folder")
    rel = np.array(listing.relpaths, dtype=object)
    return {
        "calib": D.SplitPart(list(rel[mask]), listing.labels[mask]),
        "test": D.SplitPart(list(rel[~mask]), listing.labels[~mask]),
    }


def dataset_parts(dataset: str) -> tuple[Path, dict[str, D.SplitPart]]:
    """Image folder and evaluation parts of a dataset: ImageNet calib/test, V2 test, Caltech val/test."""
    if dataset == "imagenet":
        listing = D.list_images("imagenet")
        D.check_listing_matches(listing, "imagenet")
        return listing.root, imagenet_parts(listing)
    if dataset == "imagenetv2":
        listing = D.list_images("imagenetv2")
        D.check_listing_matches(listing, "imagenetv2")
        return listing.root, {"test": D.SplitPart(listing.relpaths, listing.labels)}
    if dataset == "caltech256":
        parts = D.load_caltech_split()
        return dataset_dir("caltech256"), {"val": parts["val"], "test": parts["test"]}
    raise KeyError(dataset)


def _limit(part: D.SplitPart, n: int | None) -> D.SplitPart:
    if n is None or n >= len(part.relpaths):
        return part
    return D.SplitPart(part.relpaths[:n], part.labels[:n])


# ----------------------------------------------------------------------------------------------
# G9: choice of the CLIP ViT-B/16 checkpoint


def stage_g9(device: torch.device, num_workers: int | None = None, limit: int | None = None) -> dict:
    """Score every G9 candidate on the ImageNet calibration split and choose the one whose accuracy
    at 224 is closest to the paper's ViT-B base line [USER 2026-12-02: G9 rule][GAP G9]."""
    log = get_logger()
    listing = D.list_images("imagenet")
    calib = _limit(imagenet_parts(listing)["calib"], limit)
    rows = []
    for tag in M.g9_candidates():
        spec = M.candidate_spec(tag)
        row = {"tag": tag, "n_calibration": len(calib.relpaths)}
        for which, resolution in (("224", M.OPERATING_RESOLUTION), ("native", M.native_resolution(spec))):
            if which == "native" and resolution == M.OPERATING_RESOLUTION:
                row["native_resolution"] = resolution
                row["acc_native"] = row["acc_224"]
                continue
            model = M.build_model(spec, num_classes=1000, pretrained=True, resolution=resolution)
            transform = M.eval_transform(spec, resolution=resolution, native=(which == "native"))
            ds = D.ImageListDataset(listing.root, calib.relpaths, calib.labels, transform)
            loader = D.make_loader(ds, INFERENCE_BATCH, num_workers=num_workers, persistent=False)
            logits, labels = compute_logits(model, loader, device)
            acc = float((logits.argmax(1) == labels).mean() * 100)
            if which == "224":
                row["acc_224"] = acc
                row["se_224"] = float(math.sqrt(acc / 100 * (1 - acc / 100) / len(labels)) * 100)
                row["transform_224"] = repr(transform).replace("\n", " ")
            else:
                row["native_resolution"] = resolution
                row["acc_native"] = acc
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        row["distance_to_target"] = abs(row["acc_224"] - G9_TARGET_ACC)
        log.info("G9 %s: acc@224 %.2f%%, native (%d) %.2f%%", tag, row["acc_224"], row["native_resolution"],
                 row["acc_native"])
        rows.append(row)
    ranked = sorted(rows, key=lambda r: (r["distance_to_target"], r["tag"]))
    for i, row in enumerate(ranked):
        row["rank"] = i + 1
    _write_csv(results_dir() / "setup" / "g9_candidates.csv", ranked)
    choice = {
        "chosen": ranked[0]["tag"],
        "runner_up": ranked[1]["tag"] if len(ranked) > 1 else None,
        "target_acc_percent": G9_TARGET_ACC,
        "rule": "LAION-2B CLIP ViT-B/16 timm classifiers with a 1000-class head; the one whose ImageNet "
                "accuracy is closest to the paper's App. G base line [USER 2026-12-02]",
        "measured_on": f"ImageNet calibration split ({len(calib.relpaths)} images) at 224 x 224 [GAP G9, G12]",
        "candidates": [{k: r[k] for k in ("tag", "acc_224", "acc_native", "native_resolution", "rank")} for r in ranked],
        "metadata": run_metadata(),
    }
    if limit is None:
        write_json(M.g9_choice_path(), choice)
    return choice


# ----------------------------------------------------------------------------------------------
# Memory and speed test of the FT configurations


def _ft_trial_config(spec: M.ModelSpec, batch: int, micro: int, channels_last: bool) -> TrialConfig:
    return TrialConfig("ft", 1e-6, FT_EPOCHS, FT_WARMUP_EPOCHS, batch, micro, spec.precision,
                       channels_last=channels_last)


def stage_memfit(device: torch.device, keys=M.ALL_MODELS, vit_tag: str | None = None) -> dict:
    """Measure full fp32/bf16 FT steps on this GPU and fix the batch plan [USER 2026-12-02].

    ResNet-50/101 get batch 128 if a full fp32 FT step at 128 fits, otherwise batch 32 with the
    halved grids. For the CNNs the faster of the two memory layouts (NCHW, channels-last) that fits
    is recorded; the layout does not change the method.
    """
    log = get_logger()
    if device.type != "cuda":
        raise RuntimeError("the memory test needs a CUDA GPU")
    gpu = torch.cuda.get_device_name(device)
    plan_path = M.batch_plan_path()
    plan = read_json(plan_path) if plan_path.exists() else {}
    rows = []
    for key in keys:
        raw = M._REGISTRY[key]
        if key == M.VIT_KEY:
            tag = vit_tag or (M._g9_tag() if M.g9_choice_path().exists() else M.g9_candidates()[0])
            spec = M.get_spec(key, vit_tag=tag)
        else:
            spec = raw
        is_cnn = not M._is_vit(spec) if spec.arch else True
        layouts = (False, True) if is_cnn else (False,)
        supports_gc = spec.source == "timm"  # timm models offer set_grad_checkpointing
        batches = [128, 32] if raw.batch is None else [raw.batch]
        decided = None
        for batch in batches:
            micro = raw.micro_batch or batch

            def measure(attempts):
                found = []
                for cl, gc in attempts:
                    cfg = _ft_trial_config(spec, batch, micro, cl)
                    cfg.grad_checkpointing = gc
                    model = M.build_model(spec, num_classes=257, pretrained=False)
                    res = measure_train_step(model, cfg, 257, device, steps=3)
                    del model
                    rows.append({"model": key, "batch": batch, "micro_batch": micro, "precision": spec.precision,
                                 "channels_last": cl, "grad_checkpointing": gc, **res, "gpu": gpu})
                    log.info("memfit %s batch %d micro %d %s channels_last=%s checkpointing=%s: fits=%s peak %.0f MiB, "
                             "%.3f s/step", key, batch, micro, spec.precision, cl, gc, res["fits"],
                             res["peak_mib"] or -1, res["seconds_per_step"] or float("nan"))
                    if res["fits"]:
                        found.append((res["seconds_per_step"], cl, gc, res))
                return found

            options = measure([(cl, False) for cl in layouts])
            if not options and batch == batches[-1] and supports_gc:
                # [DEV] the group's batch does not fit in fp32: recompute activations instead of
                # changing the batch, the precision or the BatchNorm statistics
                options = measure([(cl, True) for cl in layouts])
            if options:
                _, cl, gc, res = min(options, key=lambda o: o[0])
                decided = {"batch": batch, "micro_batch": micro, "precision": spec.precision, "channels_last": cl,
                           "grad_checkpointing": gc, "peak_mib": round(res["peak_mib"], 1),
                           "seconds_per_step": round(res["seconds_per_step"], 4),
                           "rule": ("batch 128 if a full fp32 FT step fits, otherwise 32 [USER 2026-12-02]"
                                    if raw.batch is None else "batch fixed by the group [USER 2026-12-02]")}
                if gc:
                    decided["deviation"] = ("[DEV] activation checkpointing: a full fp32 step at the group's batch "
                                            "does not fit otherwise; BatchNorm running statistics are updated once "
                                            "per step as without checkpointing")
                break
        if decided is None:
            log.error("memfit %s: no configuration fits; see results/setup/memfit.csv", key)
            decided = {"batch": batches[-1], "fits": False}
        decided["measured_on"] = gpu
        plan[key] = decided
    plan["_note"] = ("Measured by `python -m duos memfit` on the local GPU; reused unchanged in every "
                     "environment [USER 2026-12-02].")
    write_json(plan_path, plan)
    _write_csv(results_dir() / "setup" / "memfit.csv", rows)
    return plan


# ----------------------------------------------------------------------------------------------
# FLOPs


def stage_flops(keys=None) -> list[dict]:
    """fvcore FLOPs of every model with the ImageNet (1000) and Caltech (257) heads [GAP G10]."""
    log = get_logger()
    rows = []
    specs = []
    for key in keys or M.ALL_MODELS:
        if key == M.VIT_KEY:
            for tag in M.g9_candidates():
                specs.append((key, tag, M.candidate_spec(tag)))
        else:
            specs.append((key, None, M._REGISTRY[key]))
    for key, tag, spec in specs:
        for num_classes in (1000, 257):
            fc = count_model(spec, num_classes)
            rows.append({
                "model": key, "weights": spec.weights, "num_classes": num_classes, "resolution": fc.resolution,
                "macs": fc.total, "gflops": round(fc.gflops, 6), "params": fc.params,
                "unsupported_ops": ";".join(f"{k}:{v}" for k, v in sorted(fc.unsupported.items())),
                "by_operator": ";".join(f"{k}:{v}" for k, v in sorted(fc.by_operator.items())),
                "fused_attention_modules_disabled": fc.extras["fused_attention_modules_disabled"],
            })
            log.info("FLOPs %s (%s, %d classes): %.4f G, %d parameters", key, spec.weights, num_classes, fc.gflops,
                     fc.params)
    _write_csv(results_dir() / "setup" / "flops.csv", rows)
    return rows


def flops_table() -> dict[tuple[str, int], float]:
    """(model key, num_classes) -> GFLOPs, for the registry models and the chosen G9 tag."""
    path = results_dir() / "setup" / "flops.csv"
    rows = read_csv(path)
    chosen = M._g9_tag() if M.g9_choice_path().exists() else None
    runner = read_json(M.g9_choice_path()).get("runner_up") if chosen else None
    out = {}
    for r in rows:
        key = r["model"]
        if key == M.VIT_KEY:
            if r["weights"] == chosen:
                out[(M.VIT_KEY, int(r["num_classes"]))] = float(r["gflops"])
            if r["weights"] == runner:
                out[(M.VIT_RUNNER_UP_KEY, int(r["num_classes"]))] = float(r["gflops"])
        else:
            out[(key, int(r["num_classes"]))] = float(r["gflops"])
    return out


# ----------------------------------------------------------------------------------------------
# Inference


def _caltech_checkpoint(key: str, run_root: Path | None = None) -> Path:
    run_root = run_root or runs_root() / key
    selected = read_json(run_root / "selected.json")
    return run_root / selected["ft"]["checkpoint"]


def stage_infer(dataset: str, keys, device: torch.device, num_workers: int | None = None, force: bool = False,
                limit: int | None = None, out_root: Path | None = None, run_root_fn=None) -> list[dict]:
    """fp32 logits of each model on each evaluation part of `dataset` [GAP G20]."""
    log = get_logger()
    root, parts = dataset_parts(dataset)
    num_classes = D.NUM_CLASSES[dataset]
    infos = []
    for key in keys:
        spec = M.get_spec(key)
        paths = {}
        for part in parts:
            path = logits_path(dataset, key, part)
            if out_root is not None:
                path = Path(out_root) / path.relative_to(artifacts_dir())
            paths[part] = path
        todo = [p for p in parts if force or not paths[p].exists()]
        if not todo:
            log.info("%s %s: logits exist, skipped", dataset, key)
            continue
        if dataset == "caltech256":
            model = M.build_model(spec, num_classes=num_classes, pretrained=False)
            ckpt = _caltech_checkpoint(key, run_root_fn(key) if run_root_fn else None)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            source = f"Caltech 256 LP-FT checkpoint {ckpt.parent.name}/{ckpt.name}"
        else:
            model = M.build_model(spec, num_classes=1000, pretrained=True)
            source = f"pretrained {spec.weights}"
        transform = M.eval_transform(spec)
        channels_last = M.layout_channels_last(key) if not M._is_vit(spec) else False
        for part in todo:
            sp = _limit(parts[part], limit)
            ds = D.ImageListDataset(root, sp.relpaths, sp.labels, transform)
            loader = D.make_loader(ds, INFERENCE_BATCH, num_workers=num_workers, persistent=False)
            t0 = time.time()
            info = run_and_save(model, loader, device, paths[part], sp.relpaths, sp.labels, {
                "dataset": dataset, "part": part, "model": key, "weights": spec.weights, "source": source,
                "resolution": M.OPERATING_RESOLUTION, "transform": repr(transform).replace("\n", " "),
                "precision": "fp32", "limit": limit,
            }, channels_last=channels_last)
            logits = load_logits(paths[part])
            acc = float((logits.logits.argmax(1) == logits.labels).mean())
            summary = {"dataset": dataset, "model": key, "part": part, "n": len(logits), "seconds": round(time.time() - t0, 1)}
            if part != "test":  # validation and calibration only; never test metrics here
                summary["accuracy"] = acc
            log.info("%s %s %s: %d images in %.0f s%s", dataset, key, part, len(logits), summary["seconds"],
                     f", accuracy {acc:.4f}" if part != "test" else "")
            infos.append(summary)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return infos


# ----------------------------------------------------------------------------------------------
# Checks against library metadata and the paper


def stage_check(device: torch.device, num_workers: int | None = None) -> dict:
    """Calibration-split accuracy of the torchvision checkpoints against `weights.meta` (within 3 SE),
    fvcore GFLOPs against `weights.meta` (within 5%) [LIB torchvision==0.29.1: weights.meta], and the
    ConvNeXt-B / ResNet-50 sizes stated in the paper [P §3.1, Tab. 2]."""
    from .paper_reference import CONVNEXT_B_STATED, RESNET50_STATED_GFLOPS

    log = get_logger()
    flops = flops_table()
    out = {"accuracy": [], "flops": [], "paper": [], "passed": True}
    torchvision_keys = [k for k in M.ALL_MODELS if M._REGISTRY[k].source == "torchvision"]
    for key in M.ALL_MODELS:
        path = logits_path("imagenet", key, "calib")
        if not path.exists():
            stage_infer("imagenet", [key], device, num_workers=num_workers)
        ls = load_logits(path)
        acc = float((ls.logits.argmax(1) == ls.labels).mean() * 100)
        se = math.sqrt(acc / 100 * (1 - acc / 100) / len(ls)) * 100
        row = {"model": key, "calib_acc": round(acc, 3), "se": round(se, 3), "n": len(ls)}
        if key in torchvision_keys:
            meta = M._tv_weights(M._REGISTRY[key].weights).meta
            ref = meta["_metrics"]["ImageNet-1K"]["acc@1"]
            row.update(meta_acc=ref, z=round((acc - ref) / se, 2), ok=abs(acc - ref) <= 3 * se)
            g = flops[(key, 1000)]
            ok = abs(g - meta["_ops"]) / meta["_ops"] <= 0.05
            out["flops"].append({"model": key, "fvcore_gflops": g, "meta_gflops": meta["_ops"],
                                 "rel_diff": round((g - meta["_ops"]) / meta["_ops"], 4), "ok": ok})
            out["passed"] &= bool(row["ok"]) and ok
        out["accuracy"].append(row)
        log.info("check %s: calib acc %.2f%% +/- %.2f%s", key, acc, se,
                 f" (weights.meta {row['meta_acc']}%, z {row['z']})" if "meta_acc" in row else "")
    cnx = M._tv_weights(M._REGISTRY["convnext_base"].weights).meta
    out["paper"] = [
        {"claim": "ConvNeXt-B ImageNet accuracy 84.1% [P §3.1]", "ours": cnx["_metrics"]["ImageNet-1K"]["acc@1"],
         "source": "weights.meta"},
        {"claim": "ConvNeXt-B 15 GFLOPs [P §3.1]", "ours": flops[("convnext_base", 1000)], "source": "fvcore",
         "stated": CONVNEXT_B_STATED["gflops"]},
        {"claim": "ConvNeXt-B 89M parameters [P §3.1]", "ours": cnx["num_params"] / 1e6, "source": "weights.meta",
         "stated": CONVNEXT_B_STATED["params_m"]},
        {"claim": "ResNet-50 4.1 GFLOPs [P Tab. 2]", "ours": flops[("resnet50", 1000)], "source": "fvcore",
         "stated": RESNET50_STATED_GFLOPS},
    ]
    out["metadata"] = run_metadata()
    write_json(results_dir() / "setup" / "check.json", out)
    return out


# ----------------------------------------------------------------------------------------------
# Caltech 256 LP -> FT


def runs_root() -> Path:
    return artifacts_dir() / "runs" / "caltech256"


def _lr_dir(lr: float) -> str:
    return f"lr_{lr:.3g}"


def _features(spec: M.ModelSpec, root: Path, parts: dict, device, num_workers, cache_dir: Path, log) -> dict:
    out = {}
    model = None
    for name, part in parts.items():
        path = cache_dir / f"{name}.pt"
        if path.exists():
            blob = torch.load(path, map_location="cpu", weights_only=True)
            if blob["n"] == len(part.relpaths):
                out[name] = (blob["features"], blob["labels"])
                continue
        if model is None:
            model = M.build_model(spec, num_classes=1000, pretrained=True)
            extractor = M.FeatureExtractor(model, spec)
        ds = D.ImageListDataset(root, part.relpaths, part.labels, M.eval_transform(spec))
        loader = D.make_loader(ds, INFERENCE_BATCH, num_workers=num_workers, persistent=False)
        t0 = time.time()
        feats, labels = extract_features(extractor, loader, device)
        if not torch.equal(labels, torch.as_tensor(part.labels)):
            raise RuntimeError("feature labels differ from the split listing")
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"features": feats, "labels": labels, "n": len(labels), "seconds": time.time() - t0}, path)
        log.info("features %s %s: %s in %.0f s", spec.key, name, tuple(feats.shape), time.time() - t0)
        out[name] = (feats, labels)
    if model is not None:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def lpft_existing(key: str, smoke: bool = False, run_root: Path | None = None) -> list[str]:
    """What a new LP-FT call for `key` would reuse from its run folder: cached features, finished
    trials (skipped) and interrupted trials (resumed from their last epoch). Empty if nothing."""
    run_root = Path(run_root) if run_root is not None else (artifacts_dir() / "smoke" / "runs" / key if smoke
                                                           else runs_root() / key)
    found = []
    feats = sorted(p.stem for p in (run_root / "features").glob("*.pt"))
    if feats:
        found.append(f"cached features ({', '.join(feats)})")
    for phase in ("lp", "ft"):
        for tdir in sorted((run_root / phase).glob("lr_*")):
            if (tdir / "result.json").exists():
                status = read_json(tdir / "result.json").get("status", "finished")
                found.append(f"{phase.upper()} {tdir.name}: {status} (skipped)")
            elif (tdir / "last.pt").exists():
                epoch = torch.load(tdir / "last.pt", map_location="cpu", weights_only=False)["state"]["epoch"]
                found.append(f"{phase.upper()} {tdir.name}: interrupted after epoch {epoch} (resumed)")
    if (run_root / "selected.json").exists():
        found.append("selected.json (selection done)")
    return found


def stage_lpft(key: str, device: torch.device, num_workers: int | None = None, smoke: bool = False,
               run_root: Path | None = None, results_root: Path | None = None) -> dict:
    """Linear probing then fine-tuning of one model on Caltech 256 [P App. A.2][USER 2026-12-02].

    `smoke=True` runs a tiny version (2 steps per epoch, 2 LP epochs and 2 FT epochs, two LP and one FT
    learning rate) into a separate folder, to test the pipeline end to end.
    """
    log = get_logger()
    spec = M.get_spec(key)
    run_root = Path(run_root) if run_root is not None else (artifacts_dir() / "smoke" / "runs" / key if smoke
                                                           else runs_root() / key)
    results_root = Path(results_root) if results_root is not None else (
        run_root / "results" if smoke else results_dir() / "caltech256" / "lpft" / key)
    t_start = time.time()
    root = dataset_dir("caltech256")
    split = D.load_caltech_split()
    train, val = split["train"], split["val"]
    lp_lrs, ft_lrs = list(spec.lp_lrs), list(spec.ft_lrs)
    lp_epochs, ft_epochs, ft_warmup = LP_EPOCHS, FT_EPOCHS, FT_WARMUP_EPOCHS
    if smoke:
        train, val = _limit(train, 2 * spec.batch), _limit(val, 64)
        lp_lrs, ft_lrs = lp_lrs[:2], ft_lrs[:1]
        lp_epochs, ft_epochs, ft_warmup = 2, 2, 1
    num_classes = D.NUM_CLASSES["caltech256"]
    channels_last = M.layout_channels_last(key) and not M._is_vit(spec)

    # 1. Linear probing on cached features [GAP G16]
    feats = _features(spec, root, {"train": train, "val": val}, device, num_workers, run_root / "features", log)
    lp_results = []
    for lr in lp_lrs:
        tdir = run_root / "lp" / _lr_dir(lr)
        if (tdir / "result.json").exists():
            lp_results.append(read_json(tdir / "result.json"))
            continue
        cfg = TrialConfig("lp", lr, lp_epochs, LP_WARMUP_EPOCHS, spec.batch, spec.batch, "fp32")
        res, head_state = train_linear_probe(*feats["train"], *feats["val"], cfg, num_classes, device,
                                             log_prefix=f"{key} ")
        tdir.mkdir(parents=True, exist_ok=True)
        torch.save(head_state, tdir / "head.pt")
        res["checkpoint"] = "head.pt"
        write_json(tdir / "result.json", res)
        lp_results.append(res)
    lp_best = select_trial(lp_results)
    lp_dir = run_root / "lp" / _lr_dir(lp_best["config"]["lr"])
    head_state = torch.load(lp_dir / "head.pt", map_location="cpu", weights_only=True)
    log.info("%s LP selected: lr %.3g, epoch %d, val acc %.4f", key, lp_best["config"]["lr"], lp_best["best"]["epoch"],
             lp_best["best"]["val_acc"])

    # 2. Fine-tuning from the best LP head [P App. A.2]
    mean, std, interpolation = M.normalisation(spec)
    train_base = D.ImageListDataset(root, train.relpaths, train.labels,
                                    D.train_transform(mean, std, interpolation))  # [GAP G19]
    val_set = D.ImageListDataset(root, val.relpaths, val.labels, M.eval_transform(spec))

    def factory():
        model = M.build_model(spec, num_classes=num_classes, pretrained=True, head_seed=SEED)
        M.get_head(model, spec).load_state_dict(head_state)
        return model

    ft_results = []
    for lr in ft_lrs:
        cfg = TrialConfig("ft", lr, ft_epochs, ft_warmup, spec.batch, M.micro_batch(spec), spec.precision,
                          channels_last=channels_last, grad_checkpointing=M.grad_checkpointing(key))
        res = run_ft_trial(factory, train_base, val_set, cfg, run_root / "ft" / _lr_dir(lr), device,
                           num_workers=num_workers, log_prefix=f"{key} ")
        res["lr_dir"] = _lr_dir(lr)
        ft_results.append(res)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ft_best = select_trial(ft_results)
    if ft_best is None:
        raise RuntimeError(f"{key}: no FT trial produced a checkpoint")
    selected = {
        "model": key, "weights": spec.weights,
        "lp": {"lr": lp_best["config"]["lr"], "epoch": lp_best["best"]["epoch"], "val_acc": lp_best["best"]["val_acc"],
               "val_nll": lp_best["best"]["val_nll"]},
        "ft": {"lr": ft_best["config"]["lr"], "epoch": ft_best["best"]["epoch"], "val_acc": ft_best["best"]["val_acc"],
               "val_nll": ft_best["best"]["val_nll"], "checkpoint": f"ft/{ft_best['lr_dir']}/best.pt"},
    }
    write_json(run_root / "selected.json", selected)
    log.info("%s FT selected: lr %.3g, epoch %d, val acc %.4f", key, selected["ft"]["lr"], selected["ft"]["epoch"],
             selected["ft"]["val_acc"])

    # 3. Committed record of the search
    rows = []
    for phase, results, best in (("lp", lp_results, lp_best), ("ft", ft_results, ft_best)):
        for res in results:
            for rec in res["history"]:
                rows.append({"phase": phase, "lr": res["config"]["lr"], "epoch": rec["epoch"],
                             "train_loss": rec["train_loss"], "val_acc": rec["val_acc"], "val_nll": rec["val_nll"],
                             "val_correct": rec["val_correct"], "val_n": rec["val_n"], "lr_last": rec["lr_last"],
                             "seconds": round(rec["seconds"], 1), "trial_status": res["status"],
                             "best_epoch_of_trial": res["best"] is not None and rec["epoch"] == res["best"]["epoch"],
                             "selected": res is best and rec["epoch"] == best["best"]["epoch"]})
            if not res["history"]:
                rows.append({"phase": phase, "lr": res["config"]["lr"], "trial_status": res["status"]})
    _write_csv(results_root / "trials.csv", rows)
    ft_meta = {k: ft_best.get(k) for k in ("autocast_dtype", "grad_scaler", "precision_note")}
    summary = {
        **selected, "label": spec.label,
        "batch": spec.batch, "micro_batch": M.micro_batch(spec), "accumulation": spec.batch // M.micro_batch(spec),
        "precision": spec.precision, **ft_meta, "channels_last": channels_last,
        "grad_checkpointing": M.grad_checkpointing(key),
        "lp_grid": lp_lrs, "ft_grid": ft_lrs, "lp_epochs": lp_epochs, "ft_epochs": ft_epochs,
        "ft_warmup_epochs": ft_warmup, "weight_decay": cfg.weight_decay, "seed": SEED,
        "train_images": len(train.relpaths), "val_images": len(val.relpaths),
        "steps_per_epoch": ft_best["steps_per_epoch"], "smoke": smoke,
        "trial_status": {f"{r['phase']} {r['config']['lr']:.3g}": r["status"] for r in lp_results + ft_results},
        "hours_this_call": round((time.time() - t_start) / 3600, 3),
        "metadata": run_metadata(gpu=[g.name for g in (query_gpus() or [])]),
    }
    write_json(results_root / "summary.json", summary)
    return summary
