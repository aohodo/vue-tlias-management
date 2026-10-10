#!/usr/bin/env bash
set -euo pipefail

DEVICE=${1:-cuda:0}
CONFIG=${CONFIG:-SSED_M.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-runs/ART30Mapped_SSED}
CHECKPOINT=${CHECKPOINT:-${OUTPUT_DIR}/checkpoints/best_model.pt}
BATCH_SIZE=${BATCH_SIZE:-32}
NUM_WORKERS=${NUM_WORKERS:-0}
TARGET_SEQUENCE=${TARGET_SEQUENCE:-noise}
NUM_LAYERS=${NUM_LAYERS:-2}
D_MODEL=${D_MODEL:-128}
D_FF=${D_FF:-2048}
HEADS=${HEADS:-8}
DROPOUT=${DROPOUT:-0.1}
APPEND_MODE=${APPEND_MODE:-zero}
SEED=${SEED:-3407}
BENCHMARK_WARMUP=${BENCHMARK_WARMUP:-5}
BENCHMARK_BATCHES=${BENCHMARK_BATCHES:-30}

python test_ssed.py \
  --config "${CONFIG}" \
  --checkpoint "${CHECKPOINT}" \
  --device "${DEVICE}" \
  --output_dir "${OUTPUT_DIR}" \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --target_sequence "${TARGET_SEQUENCE}" \
  --num_layers "${NUM_LAYERS}" \
  --d_model "${D_MODEL}" \
  --d_ff "${D_FF}" \
  --heads "${HEADS}" \
  --dropout "${DROPOUT}" \
  --append_mode "${APPEND_MODE}" \
  --seed "${SEED}" \
  --benchmark_warmup "${BENCHMARK_WARMUP}" \
  --benchmark_batches "${BENCHMARK_BATCHES}" \
  --use_30mapped \
  --save_predictions
