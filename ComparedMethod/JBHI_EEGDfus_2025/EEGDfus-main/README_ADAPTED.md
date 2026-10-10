# EEGDfus adapted for EEGDenoiseNet V5.0 and SSED 19-channel datasets

This package is based on the original EEGDfus code and adds the requested adaptations:

1. `EEGDenoiseNetDataset_V5_0.py` + `config/dataset/EEGDenoiseNet.yaml` are integrated through `--dataset eegdnet`.
2. `SSEDMutiChDataset.py` + `config/dataset/SSED_M.yaml` are integrated through `--dataset ssed_eog`.
3. `SSED_EMGDataset.py` + `config/dataset/SSED_EMG.yaml` are integrated through `--dataset ssed_emg`.
4. The original single-channel model is replaced by a channel-configurable version. It supports `C=1` and `C=19` through `input_channels/output_channels`, inferred automatically from the dataset.
5. `metrics.py` is replaced with the provided 2D/3D-compatible EEGDfs-style metrics: `CC`, `RRMSE`, `RRMSE_s`, and `SNR`.
6. Testing prints parameter count in M with four decimals and inference time in ms/sample. No warm-up pass is used.
7. EEGDenoiseNet fixed-grid testing prints the per-SNR table with Noisy, Direct, and Sampling metrics.

## Main entry

Use `run_experiment.py` for all three datasets.

### EEGDenoiseNet V5.0 single-channel

```bash
python run_experiment.py \
  --dataset eegdnet \
  --dataset_config config/dataset/EEGDenoiseNet.yaml \
  --model_config config/base.yaml \
  --mode train_test \
  --device cuda:0 \
  --test_batch_size 64
```

Test an existing checkpoint:

```bash
python run_experiment.py \
  --dataset eegdnet \
  --dataset_config config/dataset/EEGDenoiseNet.yaml \
  --model_config config/base.yaml \
  --mode test \
  --checkpoint check_points/eegdnet_C1_L512/model.pth \
  --device cuda:0
```

The EEGDenoiseNet test set is assumed to be flattened in contiguous SNR blocks, matching the V5.0 loader. If `test_snr_grid` is `[-7, -5, -2, 0, 2, 6, 12]`, block 0 is `-7 dB`, block 1 is `-5 dB`, and so on.

### SSED_EOG 19-channel

```bash
python run_experiment.py \
  --dataset ssed_eog \
  --dataset_config config/dataset/SSED_M.yaml \
  --model_config config/base_multi.yaml \
  --mode train_test \
  --device cuda:0
```

### SSED_EMG 19-channel

```bash
python run_experiment.py \
  --dataset ssed_emg \
  --dataset_config config/dataset/SSED_EMG.yaml \
  --model_config config/base_multi.yaml \
  --mode train_test \
  --device cuda:0
```

## Backward-compatible launchers

The old script names are kept:

```bash
python train_eegdnet.py --mode train_test --device cuda:0
python train_ssed.py --dataset ssed_eog --mode train_test --device cuda:0
python train_ssed.py --dataset ssed_emg --mode train_test --device cuda:0
```

For EEGDenoiseNet, the old `--n_type` option can override the dataset YAML noise type:

```bash
python train_eegdnet.py --n_type EMG --mode train_test --device cuda:0
```

## Evaluation modes

Testing runs both:

- `Direct`: one-step/NFE=1 estimate from the conditional noisy EEG.
- `Sampling`: original iterative DDPM sampling path.

To skip iterative sampling for a quick check:

```bash
python run_experiment.py ... --mode test --no_sampling
```

## Important paths

Place the actual data at the paths declared in the dataset YAML files, for example:

- `./data/EEGDenoiseNet/EEG_all_epochs.npy`
- `./data/EEGDenoiseNet/EOG_all_epochs.npy` or `EMG_all_epochs.npy`
- `./data/SSED_multi_channel/Pure_Data.mat`
- `./data/SSED_multi_channel/Contaminated_Data.mat`
- `./data/SSED_EMG/Mimetic_Interfaces-Facial_Surface_EMG_Dataset_2015.zip`

## Output

Checkpoints are written by default to:

```text
check_points/<dataset>_C<channels>_L<seq_len>/model.pth
check_points/<dataset>_C<channels>_L<seq_len>/final.pth
```
