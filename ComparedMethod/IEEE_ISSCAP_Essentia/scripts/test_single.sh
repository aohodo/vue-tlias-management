#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/test_single.sh cuda:0
# Optional environment variables:
#   CONFIG, CKPT, OUT_DIR, BATCH_SIZE, EVAL_CHANNEL_CHUNK, NUM_WORKERS, EXTRA_ARGS

DEVICE=${1:-${DEVICE:-cuda:0}}
CONFIG=${CONFIG:-SSED_M.yaml}
CKPT=${CKPT:-runs/Essentia_SSED/checkpoints/best_model.pt}
OUT_DIR=${OUT_DIR:-runs/Essentia_SSED/test_only}
BATCH_SIZE=${BATCH_SIZE:-4}
EVAL_CHANNEL_CHUNK=${EVAL_CHANNEL_CHUNK:-128}
NUM_WORKERS=${NUM_WORKERS:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}

python test_ssed.py \
  --config "${CONFIG}" \
  --checkpoint "${CKPT}" \
  --device "${DEVICE}" \
  --output_dir "${OUT_DIR}" \
  --batch_size "${BATCH_SIZE}" \
  --eval_channel_chunk "${EVAL_CHANNEL_CHUNK}" \
  --num_workers "${NUM_WORKERS}" \
  --save_predictions \
  ${EXTRA_ARGS}
