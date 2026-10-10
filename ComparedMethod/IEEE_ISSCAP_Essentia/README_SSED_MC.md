# Essentia-SSED Multi-channel Adaptation

This folder contains two SSED adapters:

- `train_ssed.py`: faithful single-channel adaptation. It reshapes `[B, C, L]` into `[B*C, L]`, denoises each channel independently, and reshapes predictions back to `[B, C, L]`.
- `train_ssed_mc.py`: fixed multi-channel adaptation. It directly uses `[B, C, L] -> [B, C, L]`, where `C` is inferred from the SSED dataset. For the standard SSED setting, `C=19`.

The multi-channel version is intended as an additional comparison named `Essentia-MC`. It is not the original Essentia baseline because the released model is single-channel-oriented.

## Data layout

```text
Essentia-SSED-MC/
  data/
    SSED_multi_channel/
      Pure_Data.mat
      Contaminated_Data.mat
```

The paths are read from `SSED_M.yaml`.

## Install on Python 3.12

```bash
pip install -r requirements_py312.txt
```

## Run single-channel baseline

```bash
python train_ssed.py \
  --config SSED_M.yaml \
  --device cuda:0 \
  --epochs 50 \
  --batch_size 4 \
  --max_channel_batch 64 \
  --eval_channel_chunk 128 \
  --save_predictions
```

## Run multi-channel adaptation

```bash
python train_ssed_mc.py \
  --config SSED_M.yaml \
  --device cuda:0 \
  --epochs 50 \
  --batch_size 2 \
  --save_predictions
```

If memory is insufficient, use:

```bash
python train_ssed_mc.py \
  --config SSED_M.yaml \
  --device cuda:0 \
  --epochs 50 \
  --batch_size 1 \
  --disable_ldm_attention \
  --save_predictions
```

`--disable_ldm_attention` disables the latent-diffusion cross-attention path and falls back to linear attention. Use this only as a low-memory fallback; the default setting keeps the Essentia attention path.

## Output

Single-channel output defaults to:

```text
runs/Essentia_SSED/
```

Multi-channel output defaults to:

```text
runs/Essentia_MC_SSED/
```

The multi-channel prediction files are saved as:

```text
runs/Essentia_MC_SSED/
  checkpoints/best_model.pt
  checkpoints/last_model.pt
  test_metrics.json
  predictions/test_predictions.npz
  predictions/EEG_clean_SSED.npy
  predictions/EEG_noise_SSED.npy
  predictions/EEG_denoised_Essentia_MC_SSED.npy
```

Metrics are computed by the provided `metrics.py` and include:

```text
mse, rrmse_t, rrmse_f, cc, snr, snr_improvement
```
