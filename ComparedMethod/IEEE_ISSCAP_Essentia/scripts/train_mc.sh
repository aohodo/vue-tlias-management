#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/train_mc.sh cuda:0
# Optional environment variables:
#   CONFIG, OUT_DIR, EPOCHS, BATCH_SIZE, LR, NUM_WORKERS, EXTRA_ARGS

DEVICE=${1:-${DEVICE:-cuda:0}}
CONFIG=${CONFIG:-SSED_M.yaml}
OUT_DIR=${OUT_DIR:-runs/Essentia_MC_SSED}
EPOCHS=${EPOCHS:-50}
BATCH_SIZE=${BATCH_SIZE:-2}
LR=${LR:-1e-5}
NUM_WORKERS=${NUM_WORKERS:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}

python train_ssed_mc.py \
  --config "${CONFIG}" \
  --device "${DEVICE}" \
  --output_dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --num_workers "${NUM_WORKERS}" \
  --save_predictions \
  ${EXTRA_ARGS}
