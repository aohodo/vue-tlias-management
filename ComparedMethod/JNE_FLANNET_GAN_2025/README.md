# FLANet multichannel reproduction for SSED EMG/EOG

PyTorch reproduction-style implementation of FLANet adapted to multi-channel EEG artifact removal.

Original FLANet is described for single-channel EEG. This package keeps the core design: multiscale temporal convolution, spatial-spectral attention, circular dilated convolution reconstruction, least-squares adversarial training, and an SDD/DPP-style feature diversity loss.

## Data format

Each dataset folder should contain:

```text
train.npz
val.npz
test.npz
```

Each npz must contain:

```python
clean: [N, 19, 512]
noisy: [N, 19, 512]
```

The returned `TensorDataset` order is `(clean, noisy)`, matching your diffusion code style.

## Train

```bash
pip install -r requirements.txt
python train.py --config configs/ssed_emg.yaml
python train.py --config configs/ssed_eog.yaml
```

Change `data.data_path` in the YAML before training.

## Infer

```bash
python infer.py --config configs/ssed_emg.yaml --ckpt runs/flanet_ssed_emg/best.pt --out outputs/emg_predictions.npz
```

The output npz contains `clean`, `noisy`, and `denoised`.

## Notes

For difficult EMG, start with `beta: 0.05~0.1` if SDD makes training unstable, then raise it toward `0.3`. If GPU memory is tight, reduce batch size to 32/64. SDD uses batch-level eigen decomposition, so it is more expensive than pure MSE training.
