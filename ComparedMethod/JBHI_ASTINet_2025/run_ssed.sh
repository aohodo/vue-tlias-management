#!/usr/bin/env bash
set -e
python train.py --config SSED_M.yaml --device cuda:0 --epochs 50 --batch-size 16 --lr 5e-5 --out-dir runs/ASTI_SSED
