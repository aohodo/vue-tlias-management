#!/usr/bin/env bash
set -euo pipefail

DEVICE=${1:-cuda:0}
CONFIG=${CONFIG:-config/SSED_EMG.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-runs/ART30Mapped_SSED}
EPOCHS=${EPOCHS:-60}
BATCH_SIZE=${BATCH_SIZE:-32}
LR=${LR:-0.01}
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

python train_ssed.py \
  --config "${CONFIG}" \
  --device "${DEVICE}" \
  --output_dir "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" \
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
