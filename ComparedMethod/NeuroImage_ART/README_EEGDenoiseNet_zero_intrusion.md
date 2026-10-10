# ART EEGDenoiseNet zero-intrusion adapter

This patch adds an EEGDenoiseNet V5.0 evaluation/training entry for NeuroImage ART without modifying the original ART/SSED files.

Added files only:

```text
run_art_eegdnet.py
eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py
eegdnet_adapter/EEGDenoiseNet.yaml
eegdnet_adapter/metrics_eegdnet.py
eegdnet_adapter/__init__.py
README_EEGDenoiseNet_zero_intrusion.md
```

No SSED_EOG or SSED_EMG integration is included in this adapter. ART is treated as a standard denoising model, so no Direct/Sampling split is reported.

## Install patch

Run from the project root:

```bash
cd .
unzip -o NeuroImage_ART_EEGDenoiseNet_zero_intrusion_patch.zip -d .
```

## Compile check

```bash
cd ./ComparedMethod/NeuroImage_ART
python -m py_compile run_art_eegdnet.py
python -m py_compile eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py
python -m py_compile eegdnet_adapter/metrics_eegdnet.py
```

## 20-epoch train + test

```bash
cd ./ComparedMethod/NeuroImage_ART

python run_art_eegdnet.py \
  --mode train_test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --output_dir runs/ART_EEGDenoiseNet_ep20 \
  --device cuda:0 \
  --epochs 20 \
  --batch_size 8 \
  --test_batch_size 8 \
  --lr 1e-4 \
  --valid_epoch_interval 5
```

## Test only

```bash
cd ./ComparedMethod/NeuroImage_ART

python run_art_eegdnet.py \
  --mode test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --checkpoint runs/ART_EEGDenoiseNet_ep20/checkpoints/best_model.pt \
  --output_dir runs/ART_EEGDenoiseNet_ep20_test \
  --device cuda:0 \
  --test_batch_size 8
```

The script prints parameter count in M, no-warm-up inference time in ms/sample, overall metrics, and the EEGDenoiseNet fixed-SNR table.
