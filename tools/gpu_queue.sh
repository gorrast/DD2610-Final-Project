#!/usr/bin/env bash
# Run the inference jobs one after another on the local machine (Git Bash):
#   bash tools/gpu_queue.sh [stage ...]
# Stages: imagenet, imagenetv2 (the default, in this order) and caltech. Run caltech only after the
# LP-FT runs, which the group does in notebooks/<env>/01_lpft.ipynb [USER 2026-12-02]; it needs
# their selected checkpoints (artifacts/runs/caltech256/<model>/selected.json).
# Every stage skips finished work, so the queue can be restarted after an interruption. Each
# `python -m duos` call waits for an idle GPU first. Logs: artifacts/logs/queue_<stage>.log
set -u
cd "$(dirname "$0")/.."
source tools/env.sh

stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(imagenet imagenetv2)

for stage in "${stages[@]}"; do
  case "$stage" in
    imagenet|imagenetv2)
      python -m duos infer --dataset "$stage" --models all --log "artifacts/logs/queue_${stage}.log"
      python -m duos infer --dataset "$stage" --models vit_b16_clip_runnerup --log "artifacts/logs/queue_${stage}.log"
      ;;
    caltech)
      python -m duos infer --dataset caltech256 --models all --log artifacts/logs/queue_caltech256.log
      ;;
    *) echo "unknown stage $stage (LP-FT runs in notebooks/<env>/01_lpft.ipynb)" >&2; exit 2 ;;
  esac
done
