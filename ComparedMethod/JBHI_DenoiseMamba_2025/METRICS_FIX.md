# Metrics Fix

This package now uses the agreed multi-channel EEG metric convention:

1. Input shape is `[N, C, T]`.
2. Temporal metrics are computed along `T` for each sample-channel pair.
3. Results are averaged over `N` and `C`.
4. Spectral RRMSE uses a PSD-like power spectrum `|rFFT(x)|^2 / T`, not amplitude spectrum.
5. CC is Pearson correlation per channel, not flattened over all channels.

Run model evaluation:

```bash
python evaluate.py --config configs/ssed_mch.yaml --ckpt runs/denoisemamba_ssed/best.pt --split test --device cuda
```

Run noisy baseline with exactly the same metrics:

```bash
python noisy_baseline.py --config configs/ssed_mch.yaml --split test
```
