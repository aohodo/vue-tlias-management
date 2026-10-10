# ASTI-Net adapted for SSED multi-channel EEG

This package keeps the original ASTI-Net model and adds a runnable SSED pipeline.

## Files added / changed

- `SSEDMutiChDataset.py`: loader for `Pure_Data.mat` and `Contaminated_Data.mat` using sim-level train/val/test split, resampling to 256 Hz, 0.5–40 Hz filtering, windowing, and pair-wise standardization.
- `SSED_M.yaml`: default SSED configuration.
- `train.py`: rewritten runner for the uploaded SSED config. It trains, validates, tests, saves checkpoints, metrics and predictions.
- `run_ssed.sh`, `run_ssed_cuda1.sh`, `run_ssed.bat`: launch scripts.
- `models/ASTI_Net.py`: patched for safer environment compatibility. If `torchvision.ops.DeformConv2d` is unavailable due to torch/torchvision mismatch, it falls back to a normal `Conv2d` so the code can still run. For strict reproduction of ASTI-Net, install matching torch/torchvision versions with `DeformConv2d` support.

## Data layout

Put the SSED `.mat` files here by default:

```text
data/SSED_multi_channel/Pure_Data.mat
data/SSED_multi_channel/Contaminated_Data.mat
```

or edit `SSED_M.yaml`:

```yaml
noise_path: ./data/SSED_multi_channel/Contaminated_Data.mat
EEG_path: ./data/SSED_multi_channel/Pure_Data.mat
channels: 19
seq_len: 512
sample_rate: 256
split_seed: 3407
train_ratio: 0.8
val_ratio: 0.1
test_ratio: 0.1
stride_train: 256
stride_eval: 256
train_offsets: [0, 64, 128, 192]
eval_offsets: [0]
```

Optional keys supported by the runner/dataset:

```yaml
batch_size: 16
epochs: 50
learning_rate: 5e-5
original_fs: 200
do_resample: true
person_num: 54
```

## Run

Linux / server:

```bash
bash run_ssed.sh
```

Use GPU 1:

```bash
bash run_ssed_cuda1.sh
```

Manual command:

```bash
python train.py --config SSED_M.yaml --device cuda:0 --epochs 50 --batch-size 16 --lr 5e-5 --out-dir runs/ASTI_SSED
```

Windows:

```bat
run_ssed.bat
```

## Outputs

After training:

```text
runs/ASTI_SSED/checkpoints/best.pth
runs/ASTI_SSED/checkpoints/last.pth
runs/ASTI_SSED/history.json
runs/ASTI_SSED/test_metrics.json
runs/ASTI_SSED/test_predictions.npz
```

`test_predictions.npz` contains:

- `clean`: clean EEG, shape `[N, C, L]`
- `noisy`: contaminated EEG, shape `[N, C, L]`
- `denoised`: ASTI-Net output, shape `[N, C, L]`

Metrics used by the rewritten runner:

- `mse`
- `rrmse_t`
- `rrmse_f`
- `cc`
- `snr`
