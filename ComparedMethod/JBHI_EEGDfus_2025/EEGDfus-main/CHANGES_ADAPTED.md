# Adaptation changelog

## Dataset integration

Added the provided dataset loaders under `Data_Preparation/`:

- `EEGDenoiseNetDataset_V5_0.py`
- `SSEDMutiChDataset.py`
- `SSED_EMGDataset.py`

Added the corresponding YAML files under `config/dataset/`:

- `EEGDenoiseNet.yaml`
- `SSED_M.yaml`
- `SSED_EMG.yaml`

The central dataset registry is `dataset_loader.py`.

## Multi-channel model support

Added `denoising_model.py`, replacing the original hard-coded 1-channel backbone with:

- `input_channels`
- `output_channels`
- `seq_len`
- configurable attention dimensions

`denoising_model_eegdnet.py` and `denoising_model_seed.py` now re-export the new model for backward compatibility.

## Evaluation

Replaced `metrics.py` with the provided 2D/3D-compatible metrics.

Added `evaluate.py`, which supports:

- Noisy baseline metrics
- Direct one-step/NFE=1 inference metrics
- Sampling inference metrics
- parameter count printed as M with four decimals
- inference time printed without warm-up
- EEGDenoiseNet fixed-SNR table

## DDPM

Added `DDPM.direct_denoising()` for the one-step direct estimate. The original `DDPM.denoising()` sampling path is retained.

## Entry scripts

Added/updated:

- `run_experiment.py`: unified train/test entry
- `train_eegdnet.py`: backward-compatible EEGDenoiseNet launcher
- `train_ssed.py`: backward-compatible SSED launcher
- `test_model.py`: test-only convenience launcher
