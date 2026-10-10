# Essentia-SSED Adaptation

This package adapts the released Essentia code to the SSED multi-channel EEG denoising protocol used in this project.

## What was adapted

1. The original Essentia implementation is a single-channel diffusion model with hard-coded signal length 1000.
2. This version makes the main diffusion U-Net, semantic encoder, and sampler dynamic-length and defaults to `seq_len=512` from `SSED_M.yaml`.
3. Because the original model is single-channel, SSED multi-channel samples `[B, C, T]` are adapted by flattening channels during training: `[B, C, T] -> [B*C, T]`.
4. During validation and testing, channel-wise predictions are reshaped back to `[B, C, T]`, and metrics are computed with the project `metrics.py`.
5. The original code is kept under `original_Essentia/Code` for reference. The runnable SSED adaptation is `train_ssed.py` plus the `essentia_ssed/` package.

## Data layout

Put the SSED `.mat` files here, matching `SSED_M.yaml`:

```text
Essentia-SSED-adapted/
  data/
    SSED_multi_channel/
      Pure_Data.mat
      Contaminated_Data.mat
```

Or edit the two paths in `SSED_M.yaml`.

## Environment

Your server uses Python 3.12. Do not use the original `requirments.txt`, because it pins `torch==2.1.1`, which is not a good choice for Python 3.12.

Use the lightweight requirement file:

```bash
pip install -r requirements_py312.txt
```

Install the CUDA build of PyTorch according to your server CUDA version. For example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Run

Recommended first run:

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

If GPU memory is sufficient, increase:

```bash
--batch_size 8 --max_channel_batch 128
```

If GPU memory is insufficient, reduce:

```bash
--batch_size 2 --max_channel_batch 32 --eval_channel_chunk 64
```

## Output

```text
runs/Essentia_SSED/
  checkpoints/best_model.pt
  checkpoints/last_model.pt
  train_log.txt
  test_metrics.json
  predictions/test_predictions.npz
  predictions/EEG_clean_SSED.npy
  predictions/EEG_noise_SSED.npy
  predictions/EEG_denoised_Essentia_SSED.npy
```

The printed test metrics follow the project metric script:

```text
mse, rrmse_t, rrmse_f, cc, snr, snr_improvement
```

## Notes

This is a single-channel adaptation of Essentia for a multi-channel dataset. It is suitable as a diffusion-based baseline under the same SSED protocol, but it does not model inter-channel spatial structure directly. That limitation should be stated if used in a paper.
