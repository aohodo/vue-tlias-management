# DenoiseMamba EEGDenoiseNet V5.0 zero-intrusion adapter

This patch only adds EEGDenoiseNet-specific runner and adapter files. It does not modify the original DenoiseMamba/SSED files.

Added files:

```text
run_denoisemamba_eegdnet.py
eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py
eegdnet_adapter/EEGDenoiseNet.yaml
eegdnet_adapter/metrics_eegdnet.py
eegdnet_adapter/__init__.py
```

No SSED_EOG or SSED_EMG adapter is added in this patch.

## Syntax check

```bash
cd ./ComparedMethod/JBHI_DenoiseMamba_2025
python -m py_compile run_denoisemamba_eegdnet.py
python -m py_compile eegdnet_adapter/EEGDenoiseNetDataset_V5_0.py
python -m py_compile eegdnet_adapter/metrics_eegdnet.py
```

## Train + test, conservative 20 epoch run

```bash
cd ./ComparedMethod/JBHI_DenoiseMamba_2025

python run_denoisemamba_eegdnet.py \
  --mode train_test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --output_dir runs/DenoiseMamba_EEGDenoiseNet_ep20 \
  --device cuda:0 \
  --epochs 20 \
  --batch_size 8 \
  --test_batch_size 8 \
  --lr 1e-4 \
  --valid_epoch_interval 5
```

If the GPU is stable, batch size can be increased to 16 or 32.

## Test only

```bash
cd ./ComparedMethod/JBHI_DenoiseMamba_2025

python run_denoisemamba_eegdnet.py \
  --mode test \
  --config eegdnet_adapter/EEGDenoiseNet.yaml \
  --checkpoint runs/DenoiseMamba_EEGDenoiseNet_ep20/checkpoints/best_model.pt \
  --output_dir runs/DenoiseMamba_EEGDenoiseNet_ep20_test \
  --device cuda:0 \
  --test_batch_size 8
```

## Output

The runner prints:

```text
Parameter count in M
Noisy overall CC / RRMSE_t / RRMSE_f / SNR
DenoiseMamba overall CC / RRMSE_t / RRMSE_f / SNR / SNRi
Inference time in ms/sample without warm-up
EEGDenoiseNet fixed-SNR table
```
