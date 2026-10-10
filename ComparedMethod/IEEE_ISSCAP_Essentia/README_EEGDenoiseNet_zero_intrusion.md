# Essentia EEGDenoiseNet zero-intrusion adapter

This patch adds EEGDenoiseNet V5.0 support to `ComparedMethod/IEEE_ISSCAP_Essentia` without modifying existing Essentia/SSED files.

Added files only:

- `run_essentia_eegdnet.py`
- `eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py`
- `eegdnet_adapter/EEGDenoiseNet.yaml`
- `eegdnet_adapter/metrics_eegdnet.py`
- `eegdnet_adapter/__init__.py`

No SSED dataset is added or changed. No direct-denoising branch is evaluated. Even though Essentia is diffusion-based, this adapter reports Sampling only.

## Train + test

```bash
python run_essentia_eegdnet.py \
  --mode train_test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --output_dir runs/Essentia_EEGDenoiseNet \
  --device cuda:0 \
  --epochs 300 \
  --batch_size 128 \
  --test_batch_size 128 \
  --lr 1e-5 \
  --valid_epoch_interval 5 \
  --sampling_timesteps 10
```

## Test only

```bash
python run_essentia_eegdnet.py \
  --mode test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --checkpoint runs/Essentia_EEGDenoiseNet/checkpoints/best_model.pt \
  --output_dir runs/Essentia_EEGDenoiseNet_test \
  --device cuda:0 \
  --test_batch_size 128 \
  --sampling_timesteps 10
```

The EEGDenoiseNet fixed-grid test prints per-SNR Noisy/Sampling metrics and Sampling inference time. Timing has no warm-up.
