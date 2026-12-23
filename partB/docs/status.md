# Status

Current state of the session 2 work, so an interrupted session can continue. States: **done**,
**running**, **blocked**, **not started**. Logs of GPU jobs are under `artifacts/logs/` (local only).

Last updated: 2026-12-04 15:40. The analysis can run on a subset of the models (`MODELS` in
`03_analysis`), for the Caltech models the group has trained so far.

## Milestones

| Step | State | Notes |
|---|---|---|
| M1 Align the docs | done | Plan, gaps, sources, LLM log updated; this file created |
| M0 Environment (`.venv`) | done | Python 3.13.5, torch 2.14.1+cu130; pins in `requirements.txt`; LIB rows L1-L11 |
| M2 Core logic + unit tests | done | `duos/` package; 95 CPU unit tests and 4 slow notebook smoke tests pass (`python -m pytest -m "slow or not slow"`) |
| Prerequisites (splits, memory test, FLOPs, G9, check) | done | `check` passes (`results/setup/check.json`) |
| M3 LP-FT notebooks | done | Generated for 3 environments; smoke runs on fake data (all environments) and real data (local) pass; the check cell lists earlier runs it would reuse, the summary cell draws the LP-FT curves; Kaggle/Colab environment cells untested here |
| M4 Inference notebooks | done | Smoke run on real data (48 images per split, CPU) passes |
| M5 Analysis notebooks | done for ImageNet and V2 | Claim checks fixed first (`b880911`); ImageNet fits frozen (`6d254b9`); test metrics, bootstrap, sensitivity, figures and claims for ImageNet and V2. Caltech: the same steps after the group's LP-FT runs |
| M6 Report and freeze | done except Caltech | `docs/reproduction-report.md` written for ImageNet and V2; its tables regenerate with `python -m duos report` once the Caltech results exist |
| Export to the group's `partB/` layout `[USER 2026-12-03]` | done for ImageNet and V2 | `python -m duos export`; each notebook's last cell exports its part. `models/` and the Caltech files are written when the group's notebooks run |

## GPU jobs (local RTX 3080)

| Job | State | Log | Notes |
|---|---|---|---|
| ImageNet inference (8 models + G9 runner-up) | done | `artifacts/logs/queue_imagenet.log` | 2-3 min per model |
| ImageNet V2 inference (8 models + G9 runner-up) | done | `artifacts/logs/queue_imagenetv2.log` | about 1 min per model |
| Caltech LP-FT, all 8 models | **to be run by the group** | | In `notebooks/<env>/01_lpft.ipynb`, one model at a time `[USER 2026-12-02, second message]`. The LLM's queue was stopped. Its ResNet-18 process could not be stopped (process listing denied); it wrote nothing after 14:22 (FT trial 3 never started an epoch). At 15:12 its partial run (LP done, FT trials 1-2 at 83.6% val acc) was moved to `artifacts/llm_partial_runs/caltech256/resnet18/`, so a notebook run starts from scratch; it is not used for any result. If that process is still alive, the group can stop it. The notebook's check cell lists any earlier run it would reuse. Projected time on the 3080: about 16 h for all eight |
| Caltech LP-FT and inference, first four models | done by the group (2026-12-04) | | ConvNeXt-B, ResNet-10T, ResNet-18, ResNet-152; logits for all datasets |
| Caltech inference, other four models | waits for the group's LP-FT | | `02_inference` notebook or `bash tools/gpu_queue.sh caltech` |
| Caltech analysis | ready for the first four models | | `03_analysis` notebook with `MODELS` set to the trained models: fit, commit `results/caltech256/fits.json`, then evaluate, sensitivity, figures, claims; then `python -m duos report` |

## Blocked items

None.

## How to resume

1. Open a shell in `<repo>` and load the environment: `source tools/env.sh` (Git Bash) or
   `. tools/env.ps1` (PowerShell). Set `DUOS_DATA` to `<data>`.
2. Every GPU job is resumable: rerunning the same command skips finished trials and continues an
   interrupted trial from its last completed epoch.
