# ART-SSED Adapter

This package adapts the official Artifact Removal Transformer (ART) code to the SSED multi-channel EEG denoising protocol used in the current experiments.

The official ART model body is kept in `model/tf_model.py`. The added files are:

```text
train_ssed.py          # train ART on SSED
测试: test_ssed.py     # test ART on SSED
art_ssed_utils.py      # ART/SSED adapter utilities
SSED_M.yaml            # SSED config
SSEDMutiChDataset.py   # SSED loader
metrics.py             # SNR / CC / RRMSE_t / RRMSE_f metrics
scripts/train_art.sh   # training script
scripts/test_art.sh    # testing script
requirements_py312.txt
```

## Data placement

Put the SSED `.mat` files here:

```text
data/SSED_multi_channel/Pure_Data.mat
data/SSED_multi_channel/Contaminated_Data.mat
```

If your paths differ, edit `SSED_M.yaml`:

```yaml
EEG_path: ./data/SSED_multi_channel/Pure_Data.mat
noise_path: ./data/SSED_multi_channel/Contaminated_Data.mat
```

The loader expects the same `.mat` keys as your existing SSED pipeline:

```text
Pure_Data.mat:          sim1_resampled ... sim54_resampled
Contaminated_Data.mat:  sim1_con       ... sim54_con
```

## Install

Python 3.12 is supported by the official ART repository. Install a CUDA-matched PyTorch build first, then the remaining dependencies.

For CUDA 12.1:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_py312.txt
```

## Train

Paper-faithful default for ART:

```text
epochs = 60
batch_size = 32
learning_rate = 0.01
optimizer = Adam
target_sequence = noise   # ARTnoise, practical official inference setting
N = 2                     # official GitHub inference code uses make_model(..., N=2)
d_model = 128
heads = 8
loss = MSE
```

Run:

```bash
bash scripts/train_art.sh cuda:0
```

Override settings through environment variables:

```bash
EPOCHS=100 BATCH_SIZE=16 LR=0.001 bash scripts/train_art.sh cuda:0
```

## Test

```bash
bash scripts/test_art.sh cuda:0
```

Outputs:

```text
runs/ART_SSED/checkpoints/best_model.pt
runs/ART_SSED/checkpoints/last_model.pt
runs/ART_SSED/test_metrics.json
runs/ART_SSED/predictions/test_predictions.npz
runs/ART_SSED/predictions/EEG_clean_SSED.npy
runs/ART_SSED/predictions/EEG_noise_SSED.npy
runs/ART_SSED/predictions/EEG_denoised_ART_SSED.npy
```

Metrics include:

```text
mse
rrmse_t
rrmse_f
cc
snr
snr_improvement
```

## Notes on fidelity to ART

The NeuroImage paper describes ART as a non-autoregressive Transformer for multichannel EEG reconstruction. The decoder mask is disabled to reconstruct the complete time sequence in one step. This adapter therefore uses all-true masks rather than causal masks.

The paper evaluates three target sequences: pseudo-clean, zero matrix, and noisy input. This adapter defaults to noisy input, corresponding to the practical ARTnoise variant and the official inference code behavior.

This adapter does not perform the original ICA/ICLabel pair-generation pipeline. It uses the already-paired SSED clean/noisy windows so all baselines share the same dataset split, preprocessing, and evaluation metrics.

## Parameter count and inference time

The training and testing scripts now report model size and inference latency in `test_metrics.json`.

Additional fields include:

```text
parameters
trainable_parameters
parameters_million
trainable_parameters_million
inference_time_ms_per_batch
inference_time_ms_per_sample
throughput_samples_per_second
benchmark_warmup_batches
benchmark_batches
benchmark_samples
```

Timing measures only the model denoising forward path. It excludes metrics computation, NumPy conversion, prediction saving, and disk I/O. CUDA timing uses `torch.cuda.Event` with synchronization.

You can control the benchmark length with environment variables:

```bash
BENCHMARK_WARMUP=10 BENCHMARK_BATCHES=50 bash scripts/test_art.sh cuda:0
```

For table reporting, use:

```text
Params (M) = parameters_million
Inference time (ms/window) = inference_time_ms_per_sample
```

Keep the same `BATCH_SIZE`, device, and `BENCHMARK_BATCHES` across all baselines if you compare inference time.
