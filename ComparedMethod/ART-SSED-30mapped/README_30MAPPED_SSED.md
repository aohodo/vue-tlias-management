# ART-SSED 30-channel mapped adaptation

This package evaluates ART on SSED by internally mapping the SSED 19-channel
EEG windows to an ART-style 30-channel montage. Metrics and saved predictions
are computed only on the original 19 SSED channels.

## Data layout

Place your `.mat` files here:

```text
data/SSED_multi_channel/Pure_Data.mat
data/SSED_multi_channel/Contaminated_Data.mat
```

The included `SSED_M.yaml`, `SSEDMutiChDataset.py`, and `metrics.py` are the
same SSED protocol files used in the other baselines.

## 19 -> 30 channel mapping

The 19 available channels are copied directly into the ART30 template. Missing
channels are estimated from neighboring electrodes, for example:

```text
FC3 = (F3 + C3) / 2
FC4 = (F4 + C4) / 2
FCz = (Fz + Cz) / 2
CP3 = (C3 + P3) / 2
CP4 = (C4 + P4) / 2
CPz = (Cz + Pz) / 2
FT7 = (F7 + T3) / 2
FT8 = (F8 + T4) / 2
TP7 = (T3 + T5) / 2
TP8 = (T4 + T6) / 2
Oz  = (O1 + O2) / 2
```

The model input/output is `[B, 30, 512]` internally. The final output is selected
back to `[B, 19, 512]` before loss and metric computation.

## Install

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_py312.txt
```

## Train

```bash
bash scripts/train_art_30mapped.sh cuda:0
```

For a quick trend check:

```bash
EPOCHS=20 bash scripts/train_art_30mapped.sh cuda:0
```

## Test

```bash
bash scripts/test_art_30mapped.sh cuda:0
```

Outputs:

```text
runs/ART30Mapped_SSED/checkpoints/best_model.pt
runs/ART30Mapped_SSED/test_metrics.json
runs/ART30Mapped_SSED/predictions/test_predictions.npz
runs/ART30Mapped_SSED/predictions/EEG_denoised_ART30Mapped_SSED.npy
```

The test JSON includes reconstruction metrics, parameter count, and inference
time.
