# Status

Current state of the session 2 work, so an interrupted session can continue. States: **done**,
**running**, **blocked**, **not started**. Logs of GPU jobs are under `artifacts/logs/` (local only).

Last updated: 2026-12-02, prerequisites; GPU queue started.

## Milestones

| Step | State | Notes |
|---|---|---|
| M1 Align the docs | done | Plan, gaps, sources, LLM log updated; this file created |
| M0 Environment (`.venv`) | done | Python 3.13.5, torch 2.14.1+cu130; pins in `requirements.txt`; LIB rows L1-L11 |
| M2 Core logic + unit tests | done | `duos/` package, 75 CPU unit tests pass; analysis code follows in M5 |
| Prerequisites (splits, memory test, FLOPs, G9, check) | done except `check` | `check` needs the ImageNet calibration logits (queued) |
| M3 LP-FT notebooks | done | Generated for 3 environments; smoke runs on fake data (all environments) and real data (local) pass; Kaggle/Colab environment cells untested here |
| M4 Inference notebooks | done | Smoke run on real data (48 images per split, CPU) passes |
| M5 Analysis notebooks | not started | |
| M6 Report and freeze | not started | |

## GPU jobs (local RTX 3080)

| Job | State | Log | Notes |
|---|---|---|---|
| ImageNet + V2 inference | running | `artifacts/logs/queue_imagenet*.log` | `bash tools/gpu_queue.sh` runs ImageNet, V2, LP-FT (8 models), Caltech in order |
| Caltech LP-FT: ResNet-18 | not started | | |
| Caltech LP-FT: ConvNeXt-B | not started | | |
| Caltech LP-FT: ViT-B/16 | not started | | |
| Caltech LP-FT: ResNet-10T | not started | | |
| Caltech LP-FT: ResNet-50 | not started | | |
| Caltech LP-FT: ResNet-101 | not started | | |
| Caltech LP-FT: ResNet-152 | not started | | |
| Caltech LP-FT: ResNet-200D | not started | | |
| Caltech inference | not started | | |

## Blocked items

None.

## How to resume

1. Open a shell in `<repo>` and load the environment: `source tools/env.sh` (Git Bash) or
   `. tools/env.ps1` (PowerShell). Set `DUOS_DATA` to `<data>`.
2. Every GPU job is resumable: rerunning the same command skips finished trials and continues an
   interrupted trial from its last completed epoch.
