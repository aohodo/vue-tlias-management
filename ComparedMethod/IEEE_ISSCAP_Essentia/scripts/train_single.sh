#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/train_single.sh cuda:0
# Optional environment variables:
#   CONFIG, OUT_DIR, EPOCHS, BATCH_SIZE, LR, MAX_CHANNEL_BATCH, EVAL_CHANNEL_CHUNK, NUM_WORKERS, EXTRA_ARGS

DEVICE=${1:-${DEVICE:-cuda:0}}
CONFIG=${CONFIG:-SSED_M.yaml}
OUT_DIR=${OUT_DIR:-runs/Essentia_SSED}
EPOCHS=${EPOCHS:-50}
BATCH_SIZE=${BATCH_SIZE:-4}
LR=${LR:-1e-5}
MAX_CHANNEL_BATCH=${MAX_CHANNEL_BATCH:-64}
EVAL_CHANNEL_CHUNK=${EVAL_CHANNEL_CHUNK:-128}
NUM_WORKERS=${NUM_WORKERS:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}

python train_ssed.py \
  --config "${CONFIG}" \
  --device "${DEVICE}" \
  --output_dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --max_channel_batch "${MAX_CHANNEL_BATCH}" \
  --eval_channel_chunk "${EVAL_CHANNEL_CHUNK}" \
  --num_workers "${NUM_WORKERS}" \
  --save_predictions \
  ${EXTRA_ARGS}
