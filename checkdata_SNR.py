import numpy as np

EPS = 1e-12

def to_2d(x):
    x = np.asarray(x).squeeze()
    if x.ndim != 2:
        raise ValueError(x.shape)
    return x.astype(np.float32)

def bandpower_ratio(x, fs=256, band=(20, 80), full=(1, 95)):
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
    spec = np.fft.rfft(x, axis=-1)
    psd = np.abs(spec) ** 2

    bmask = (freqs >= band[0]) & (freqs <= band[1])
    fmask = (freqs >= full[0]) & (freqs <= min(full[1], fs / 2 - 1))

    return psd[:, bmask].mean(axis=1) / (psd[:, fmask].mean(axis=1) + EPS)

def kurtosis_np(x):
    x = x.astype(np.float64)
    mu = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True) + EPS
    z = (x - mu) / std
    return np.mean(z ** 4, axis=1)

def report(name, x, fs=256):
    x = to_2d(x)

    rms = np.sqrt(np.mean(x ** 2, axis=1) + EPS)
    std = np.std(x, axis=1)
    maxabs = np.max(np.abs(x), axis=1)
    ptp = np.max(x, axis=1) - np.min(x, axis=1)
    peak_rms = maxabs / (rms + EPS)
    burst = np.percentile(np.abs(x), 95, axis=1) / (np.mean(np.abs(x), axis=1) + EPS)
    kurt = kurtosis_np(x)
    high_ratio = bandpower_ratio(x, fs=fs)

    print("\n" + "=" * 60)
    print(name, x.shape)
    for k, v in {
        "std": std,
        "rms": rms,
        "maxabs": maxabs,
        "ptp": ptp,
        "peak_rms": peak_rms,
        "burst": burst,
        "kurtosis": kurt,
        "high_band_ratio": high_ratio,
    }.items():
        print(k, np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 99, 100]))

    bad_score = (
        np.log1p(peak_rms)
        + np.log1p(burst)
        + np.log1p(kurt)
        + np.log1p(high_ratio)
    )
    top_bad = np.argsort(bad_score)[-20:][::-1]
    print("top bad indices:", top_bad.tolist())
    print("top bad scores:", bad_score[top_bad])

file_path = "data/EEGDenoiseNet"

eeg = np.load(file_path + "/EEG_all_epochs.npy")
eog = np.load(file_path + "/EOG_all_epochs.npy")
emg = np.load(file_path + "/EMG_all_epochs.npy")

report("EEG", eeg)
report("EOG", eog)
report("EMG", emg)