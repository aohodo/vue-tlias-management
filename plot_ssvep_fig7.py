#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig.7A-style stimulus–response spectral map (Oz channel)
- Uses true labels
- For SSVEP frequencies: 8 / 10 / 12 / 14 Hz
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
import os

# =========================
# Config
# =========================
FS = 250
OZ_IDX = 6
FMAX = 50
STIM_FREQS = [8, 10, 12, 14]

# =========================
# Load data (YOU MODIFY HERE)
# =========================
X = np.load("data/OurData/S01/eeg_all.npy")       # (N, C, T)
labels = np.load("data/OurData/S01/label.npy")    # (N,)

print("X shape:", X.shape)
print("Label shape:", labels.shape)
print("Label unique:", np.unique(labels))

# ---------- 如果 label 是 0/1/2/3 ----------
# 注释掉或打开下面这段
label_map = {0: 8, 1: 10, 2: 12, 3: 14}
if set(np.unique(labels)) <= {0, 1, 2, 3}:
    labels = np.array([label_map[l] for l in labels])

# =========================
# Core function
# =========================
def stimulus_response_spectrum(X, y):
    """
    X: (N, C, T)
    y: (N,) stimulus frequency labels
    """
    spectra = []

    for f0 in STIM_FREQS:
        trials = X[y == f0]
        assert len(trials) > 0, f"No trials for {f0} Hz"

        psds = []
        for tr in trials:
            f, psd = welch(
                tr[OZ_IDX],
                fs=FS,
                nperseg=FS * 2,
                noverlap=FS
            )
            psds.append(psd)

        spectra.append(np.mean(psds, axis=0))

    spectra = np.array(spectra)
    mask = f <= FMAX
    return f[mask], spectra[:, mask]

# =========================
# Compute spectrum
# =========================
freqs, spec = stimulus_response_spectrum(X, labels)

# =========================
# Plot Fig.7A
# =========================
plt.figure(figsize=(4, 4))

im = plt.imshow(
    spec,
    aspect="auto",
    origin="lower",
    extent=[STIM_FREQS[0], STIM_FREQS[-1], freqs[0], freqs[-1]],
    cmap="Reds"
)

plt.xlabel("Stimulus frequency (Hz)")
plt.ylabel("Response frequency (Hz)")
plt.title("Stimulus–response spectrum (Oz)")

cbar = plt.colorbar(im)
cbar.set_label("Power (PSD)")

plt.tight_layout()
plt.savefig("Fig7A_SSVEP_spectrum.png", dpi=300)
plt.show()
