# Band2CleanFormer Reproduction for SSED EOG/EMG

This package reproduces the paper-level Band2CleanFormer pipeline and keeps the user's dataset interface unchanged.

Supported dataset adapters:

- `ssed_eog_multich`: compatible with `SSEDMutiChDataset.py`, reading two `.mat` files and returning `(clean, noisy)` with shape `[N, 19, 512]`.
- `ssed_emg_npz`: compatible with `SSED_EMGDataset.py`, reading `train.npz`, `val.npz`, and `test.npz`, each containing `clean` and `noisy` arrays with shape `[N, C, T]`.

The model-side adapter handles multi-channel data automatically:

```text
[B, 19, 512] -> [B*19, 512] -> FFT six-band decomposition -> Band2CleanFormer -> [B, 19, 512]
```

## Main change in this metrics version

`train.py` now reports:

- `total_params`
- `trainable_params`
- `model_state_size_mb`
- forward-only inference time
- sample throughput
- channel-segment throughput
- peak CUDA memory during benchmark

The final `runs/.../test_metrics.json` contains these fields.

The default scheduler is now `none`, so the learning rate stays fixed at `1e-3` unless you explicitly set `train.scheduler: cosine` in the YAML.

## Train

EOG:

```bash
CUDA_VISIBLE_DEVICES=1 python train.py --config configs/ssed_eog.yaml
```

EMG:

```bash
CUDA_VISIBLE_DEVICES=1 python train.py --config configs/ssed_emg.yaml
```

Faster channel-sampling versions:

```bash
CUDA_VISIBLE_DEVICES=1 python train.py --config configs/ssed_eog_channel_sample.yaml
CUDA_VISIBLE_DEVICES=1 python train.py --config configs/ssed_emg_channel_sample.yaml
```

After training, check:

```bash
cat runs/band2cleanformer_ssed_eog/test_metrics.json
cat runs/band2cleanformer_ssed_emg/test_metrics.json
```

## Evaluate an existing checkpoint with parameter count and inference time

Use this if you already have `best.pt` from a previous run and do not want to retrain:

```bash
CUDA_VISIBLE_DEVICES=1 python eval_checkpoint.py \
  --config runs/band2cleanformer_ssed_eog/config_used.yaml \
  --ckpt runs/band2cleanformer_ssed_eog/best.pt
```

The output will be saved as:

```text
runs/band2cleanformer_ssed_eog/eval_metrics_with_time.json
```

## Inference-time fields

For multi-channel SSED data, `forward_time_per_sample_ms` means one full multi-channel window `[C, T]`.

`forward_time_per_channel_segment_ms` means one single-channel window `[T]`, because the model is channel-shared internally.


## User metrics version

This package uses the uploaded `metrics(2).py` EEGDfs-style metrics for all validation,
test, checkpoint evaluation, and inference summaries.

Reported fields:
- `rrmse_t`: `RRMSE(denoised, clean)`
- `rrmse_f`: `RRMSE_s(denoised, clean)` with `NUM_FFT = 400`
- `cc`: `CC(clean, denoised)`
- `snr_in`: `SNR(clean, noisy)`
- `snr_out`: `SNR(clean, denoised)`
- `snr_imp`: `SNR_improvement(noisy, denoised, clean)`
