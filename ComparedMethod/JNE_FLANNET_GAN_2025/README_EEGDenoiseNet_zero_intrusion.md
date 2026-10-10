# FLANet-GAN EEGDenoiseNet V5.0 zero-intrusion patch

This patch is additive only. It does not modify the original FLANet-GAN source files.

Added files:

```text
run_flannet_eegdnet.py
eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py
eegdnet_adapter/EEGDenoiseNet.yaml
eegdnet_adapter/metrics_eegdnet.py
eegdnet_adapter/__init__.py
README_EEGDenoiseNet_zero_intrusion.md
```

Scope:

- EEGDenoiseNet V5.0 only.
- No SSED_EOG or SSED_EMG integration.
- FLANet-GAN is treated as a normal direct denoising model, not a diffusion model.
- Test output includes parameter count, inference time without warm-up, overall metrics, and EEGDenoiseNet SNR-level metrics.

Install patch from ColdDiffusion root:

```bash
cd .
unzip -o JNE_FLANNET_GAN_2025_EEGDenoiseNet_zero_intrusion_patch.zip -d .
```

Syntax check:

```bash
cd ./ComparedMethod/JNE_FLANNET_GAN_2025
python -m py_compile run_flannet_eegdnet.py
python -m py_compile eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py
python -m py_compile eegdnet_adapter/metrics_eegdnet.py
```

20-epoch conservative train + test:

```bash
cd ./ComparedMethod/JNE_FLANNET_GAN_2025

python run_flannet_eegdnet.py \
  --mode train_test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --output_dir runs/FLANet_GAN_EEGDenoiseNet_ep20 \
  --device cuda:0 \
  --epochs 20 \
  --batch_size 8 \
  --test_batch_size 8 \
  --lr 1e-5 \
  --valid_epoch_interval 5
```

Test an existing checkpoint:

```bash
cd ./ComparedMethod/JNE_FLANNET_GAN_2025

python run_flannet_eegdnet.py \
  --mode test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --checkpoint runs/FLANet_GAN_EEGDenoiseNet_ep20/checkpoints/best_model.pt \
  --output_dir runs/FLANet_GAN_EEGDenoiseNet_ep20_test \
  --device cuda:0 \
  --test_batch_size 8
```

If the server load is acceptable, try `--batch_size 16 --test_batch_size 16`. Keep 8 as the safe default.
