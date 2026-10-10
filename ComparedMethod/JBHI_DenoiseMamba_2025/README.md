# DenoiseMamba reproduction for SSED multi-channel EEG denoising

This repository is a modular PyTorch reproduction of **DenoiseMamba: An Innovative Approach for EEG Artifact Removal Leveraging Mamba and CNN**. It is organized for the SSED multi-channel EEG/EOG dataset you specified:

```yaml
noise_path: ./data/SSED_multi_channel/Contaminated_Data.mat
EEG_path: ./data/SSED_multi_channel/Pure_Data.mat
channels: 19
seq_len: 512
sample_rate: 256
```

The implementation follows the paper-level architecture: signal embedding, U-shaped downsampling/upsampling backbone, ConvSSD blocks, channel splitting, local convolution branch, spatiotemporal SSD/Mamba-style global branch, feature fusion, and reconstruction head.

Important note: the official source code of the paper was not included in the uploaded PDF. This repository is therefore a paper-faithful reproduction based on the architecture, equations, dataset description, metrics, and training protocol reported in the paper, not an official byte-identical implementation.

## Environment

Recommended:

```bash
conda create -n denoisemamba python=3.8 -y
conda activate denoisemamba
pip install -r requirements.txt
```

For CUDA training, install the PyTorch wheel matching your CUDA version first from the official PyTorch index, then install the rest of the requirements.

The default backend is `fallback`, which is pure PyTorch and runs directly. To use an installed Mamba2 backend, install `mamba-ssm` separately and set:

```yaml
model:
  ssd_backend: mamba2
```

If `mamba-ssm` is not installed or fails to import, the model automatically falls back to the built-in SSD-like temporal module.

## Dataset layout

Place your `.mat` files here:

```text
denoisemamba_reproduction/
  data/
    SSED_multi_channel/
      Contaminated_Data.mat
      Pure_Data.mat
```

The SSED loader expects the common keys used by your previous script:

```text
Pure_Data.mat:          sim1_resampled, sim2_resampled, ..., sim54_resampled
Contaminated_Data.mat:  sim1_con,       sim2_con,       ..., sim54_con
```

Each record should be shaped as `[channels, time]`, with `channels=19`. The loader resamples from 200 Hz to 256 Hz when `do_resample: true`, filters to 0.5--40 Hz, segments to `[N, 19, 512]`, and standardizes clean/noisy pairs using the noisy segment standard deviation.

## Quick sanity check without real data

```bash
python sanity_check.py
```

Optional toy `.mat` generation:

```bash
python tools/make_toy_mat.py --out_dir ./data/SSED_multi_channel --records 54 --duration_sec 4
python train.py --config configs/ssed_mch.yaml --epochs 1 --batch_size 8 --device cpu
python evaluate.py --config configs/ssed_mch.yaml --ckpt runs/denoisemamba_ssed/best.pt --device cpu
```

## Train on your SSED data

```bash
python train.py --config configs/ssed_mch.yaml
```

Common overrides:

```bash
python train.py --config configs/ssed_mch.yaml --device cuda --epochs 50 --batch_size 128
python train.py --config configs/ssed_mch.yaml --device cuda --fold 1
python train.py --config configs/ssed_mch.yaml --device cuda --noise_path ./data/SSED_multi_channel/Contaminated_Data.mat --EEG_path ./data/SSED_multi_channel/Pure_Data.mat
```

## Evaluate

```bash
python evaluate.py --config configs/ssed_mch.yaml --ckpt runs/denoisemamba_ssed/best.pt --device cuda
```

The evaluator reports:

- MSE
- RRMSE temporal
- RRMSE spectral, based on FFT amplitude spectra
- SNR
- CC

Results are saved to `runs/denoisemamba_ssed/test_metrics.json`.

## Module map

```text
denoisemamba/
  data/ssed_multi_channel.py       SSED .mat loading, filtering, resampling, segmentation
  models/denoisemamba.py           U-shaped DenoiseMamba network
  models/convssd.py                ConvSSD block and spatiotemporal SSD branch
  models/layers.py                 reusable convolution, RMSNorm, Mamba/fallback cores
  utils/metrics.py                 MSE, SNR, CC, RRMSE_t, RRMSE_s
  train.py                         training loop
  evaluate.py                      checkpoint evaluation
  infer.py                         single tensor/npy inference helper
```

## Tensor convention

The dataset returns `(clean, noisy)` pairs. Training uses:

```python
pred = model(noisy)
loss = MSE(pred, clean)
```

Model input/output shape is always:

```text
[B, 19, 512]
```
