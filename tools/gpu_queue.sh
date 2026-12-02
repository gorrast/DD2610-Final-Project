#!/usr/bin/env bash
# Run the long GPU jobs one after another on the local machine (Git Bash):
#   bash tools/gpu_queue.sh [stage ...]
# Stages: imagenet, imagenetv2, lpft, caltech (default: all four, in this order).
# Every stage skips finished work, so the queue can be restarted after an interruption. Each
# `python -m duos` call waits for an idle GPU first. Logs: artifacts/logs/queue_<stage>.log
set -u
cd "$(dirname "$0")/.."
source tools/env.sh

LPFT_ORDER="resnet18 convnext_base vit_b16_clip resnet10t resnet50 resnet101 resnet152 resnet200d"
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(imagenet imagenetv2 lpft caltech)

for stage in "${stages[@]}"; do
  case "$stage" in
    imagenet|imagenetv2)
      python -m duos infer --dataset "$stage" --models all --log "artifacts/logs/queue_${stage}.log"
      python -m duos infer --dataset "$stage" --models vit_b16_clip_runnerup --log "artifacts/logs/queue_${stage}.log"
      ;;
    lpft)
      for model in $LPFT_ORDER; do
        python -m duos lpft --models "$model" --log "artifacts/logs/queue_lpft_${model}.log" || echo "lpft $model failed" >&2
      done
      ;;
    caltech)
      python -m duos infer --dataset caltech256 --models all --log artifacts/logs/queue_caltech256.log
      ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
