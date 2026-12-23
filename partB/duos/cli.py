"""Command line: `python -m duos <stage> [options]`.

Stages, in the order they are normally run:

    splits    list the datasets and write the committed split files
    g9        score the CLIP ViT-B/16 candidates and record the G9 choice
    memfit    measure FT steps on this GPU and write configs/batch_plan.json
    flops     count FLOPs with fvcore (results/setup/flops.csv)
    infer     fp32 logits of models on a dataset (imagenet, imagenetv2, caltech256)
    check     compare calibration-split accuracy and FLOPs with weights.meta and the paper
    lpft      Caltech 256 linear probing then fine-tuning, one model at a time
    analyze   fit (validation only) or evaluate (test) temperatures, Duo weights and metrics
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .env import artifacts_dir, get_logger, setup_logging


def _models(value: str | None, default):
    from . import models as M

    if not value or value == "all":
        return list(default)
    keys = [v.strip() for v in value.split(",") if v.strip()]
    for k in keys:
        if k not in M.ALL_MODELS and k != M.VIT_RUNNER_UP_KEY:
            raise SystemExit(f"unknown model {k!r}; choose from {', '.join(M.ALL_MODELS)}")
    return keys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m duos", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["splits", "g9", "memfit", "flops", "infer", "check", "lpft", "analyze", "report",
                                          "export"])
    parser.add_argument("--models", help="comma-separated model keys, or 'all' (default)")
    parser.add_argument("--dataset", choices=["imagenet", "imagenetv2", "caltech256"])
    parser.add_argument("--analysis-step", choices=["fit", "evaluate", "sensitivity", "figures", "claims"], default="fit")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--limit", type=int, help="only the first N images per part (smoke tests)")
    parser.add_argument("--smoke", action="store_true", help="tiny LP-FT run into artifacts/smoke")
    parser.add_argument("--final", action="store_true",
                        help="allow a full LP-FT run from the command line (the group runs them in the notebooks)")
    parser.add_argument("--force", action="store_true", help="recompute outputs that exist")
    parser.add_argument("--no-wait", action="store_true", help="do not wait for an idle GPU")
    parser.add_argument("--part", choices=["models", "logits", "evaluation", "all"], default="all",
                        help="export: which part of the group's partB layout to write")
    parser.add_argument("--out", help="export: target folder (default: $DUOS_EXPORT or <repo>/partB)")
    parser.add_argument("--log", help="log file (default: artifacts/logs/<stage>_<time>.log)")
    args = parser.parse_args(argv)

    if args.stage == "lpft" and not (args.smoke or args.final):
        # [USER 2026-12-02] the final LP-FT runs are done by the group in notebooks/<env>/01_lpft.ipynb
        parser.error("full LP-FT runs are done by the group in notebooks/<env>/01_lpft.ipynb; use --smoke for "
                     "a test run, or --final to run the full protocol from the command line")
    log_file = Path(args.log) if args.log else artifacts_dir() / "logs" / (
        f"{args.stage}{'_' + args.dataset if args.dataset else ''}_{datetime.now():%Y%m%d_%H%M%S}.log")
    setup_logging(log_file)
    log = get_logger()
    log.info("duos %s (log: %s)", " ".join(sys.argv[1:] if argv is None else argv), log_file.name)

    from . import models as M
    from . import pipeline as P

    if args.stage == "splits":
        P.stage_splits()
    elif args.stage == "flops":
        P.stage_flops(_models(args.models, M.ALL_MODELS))
    elif args.stage == "report":
        from . import report

        log.info("refreshed report blocks: %s", ", ".join(report.refresh()))
    elif args.stage == "export":
        # [USER 2026-12-03] the group's deliverable layout; see duos/export.py
        from . import export as E

        out = Path(args.out) if args.out else None
        if args.part in ("models", "all"):
            for key in _models(args.models, E.EXPORT_MODELS):
                if (P.runs_root() / key / "selected.json").exists():
                    E.export_model(key, out=out)
                else:
                    log.info("export: %s has no finished LP-FT run; skipped", key)
        if args.part in ("logits", "all"):
            for ds in [args.dataset] if args.dataset else ["imagenet", "imagenetv2", "caltech256"]:
                E.export_logits(ds, _models(args.models, E.EXPORT_MODELS), out=out, overwrite=args.force)
        if args.part in ("evaluation", "all"):
            E.export_evaluation(out=out)
    elif args.stage == "analyze":
        from . import analysis as A

        if not args.dataset:
            raise SystemExit("--dataset is required for analyze")
        models = "all" if not args.models or args.models == "all" else _models(args.models, ())
        A.run(args.dataset, args.analysis_step, models=models)
    else:
        device = P.gpu_setup(wait=not args.no_wait)
        if args.stage == "g9":
            P.stage_g9(device, num_workers=args.num_workers, limit=args.limit)
        elif args.stage == "memfit":
            P.stage_memfit(device, _models(args.models, M.ALL_MODELS))
        elif args.stage == "check":
            P.stage_check(device, num_workers=args.num_workers)
        elif args.stage == "infer":
            if not args.dataset:
                raise SystemExit("--dataset is required for infer")
            P.stage_infer(args.dataset, _models(args.models, M.ALL_MODELS), device, num_workers=args.num_workers,
                          force=args.force, limit=args.limit)
        elif args.stage == "lpft":
            for key in _models(args.models, M.ALL_MODELS):
                P.stage_lpft(key, device, num_workers=args.num_workers, smoke=args.smoke)
    log.info("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
