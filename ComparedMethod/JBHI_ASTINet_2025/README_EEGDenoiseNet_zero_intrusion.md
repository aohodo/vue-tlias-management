# ASTI-Net EEGDenoiseNet V5.0 zero-intrusion adapter

This patch only adds an EEGDenoiseNet runner and adapter files. It does not modify the original ASTI-Net source files, SSED files, checkpoints, or configs.

Added files:

- `run_astinet_eegdnet.py`
- `eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py`
- `eegdnet_adapter/EEGDenoiseNet.yaml`
- `eegdnet_adapter/metrics_eegdnet.py`
- `eegdnet_adapter/__init__.py`

Default runner settings are conservative: `epochs=20`, `batch_size=8`, `test_batch_size=8`.

Example:

```bash
python run_astinet_eegdnet.py \
  --mode train_test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --output_dir runs/ASTINet_EEGDenoiseNet_ep20 \
  --device cuda:0 \
  --epochs 20 \
  --batch_size 8 \
  --test_batch_size 8 \
  --lr 1e-4 \
  --valid_epoch_interval 5
```

Test only:

```bash
python run_astinet_eegdnet.py \
  --mode test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --checkpoint runs/ASTINet_EEGDenoiseNet_ep20/checkpoints/best_model.pt \
  --output_dir runs/ASTINet_EEGDenoiseNet_ep20_test \
  --device cuda:0 \
  --test_batch_size 8
```
