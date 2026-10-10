#!/usr/bin/env bash
set -e
python evaluate.py --config configs/ssed_mch.yaml --ckpt runs/denoisemamba_ssed/best.pt --device cuda --split test
