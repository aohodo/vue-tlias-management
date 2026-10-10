#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

for SUB in 1 2
do
  for MODE in liu_lora_last liu_lora_both
  do
    for TARGET in eegnet eegconformer
    do
      python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
        --subject "$SUB" \
        --task three_class \
        --fold all \
        --epochs 50 \
        --baseline-epochs 50 \
        --patience 12 \
        --adapt-mode "$MODE" \
        --preserve-lambda 0.1 \
        --target-evaluator "$TARGET" \
        --eval-seeds 500,501,502 \
        --out-dir "experiments/kaya2018_task_adapt/v7_3_${MODE}_${TARGET}_sub${SUB}"
    done
  done
done
