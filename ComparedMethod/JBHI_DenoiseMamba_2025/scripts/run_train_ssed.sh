#!/usr/bin/env bash
set -e
python train.py --config configs/ssed_mch.yaml --device cuda --epochs 50 --batch_size 128
