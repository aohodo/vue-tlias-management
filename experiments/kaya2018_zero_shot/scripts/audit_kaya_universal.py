import numpy as np
import mne

from scipy.signal import butter, filtfilt, resample


BDF_PATH = "sub-1_ses-0_task-imagery_run-0_eeg.bdf"

EXPECTED_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"
]

ORIGINAL_FS = 200
TARGET_FS = 256
LOWCUT = 0.5
HIGHCUT = 40.0
WINDOW_LEN = 512
STRIDE = 512


def resample_signal(x, original_fs, target_fs):
    """x: [C, T]"""
    num_samples = int(x.shape[1] * target_fs / original_fs)

    out = np.zeros(
        (x.shape[0], num_samples),
        dtype=np.float32
    )

    for c in range(x.shape[0]):
        out[c] = resample(x[c], num_samples)

    return out


def filter_eeg(x, f1=0.5, f2=40.0, fs=256):
    """与 SSEDMutiChDataset.py 保持一致。"""
    b, a = butter(
        5,
        [f1 / fs * 2, f2 / fs * 2],
        btype="bandpass"
    )

    out = np.zeros_like(x, dtype=np.float32)

    for c in range(x.shape[0]):
        out[c] = filtfilt(b, a, x[c]).astype(np.float32)

    return out


def segment_signal(x, window_len=512, stride=512):
    """x: [C, T] -> [N, C, T]"""
    windows = []

    for start in range(0, x.shape[1] - window_len + 1, stride):
        windows.append(x[:, start:start + window_len])

    return np.stack(windows).astype(np.float32)


def universal_normalize(x, eps=1e-8):
    """
    x: [N, C, T]

    每个 window：
    整个 [19, 512] 共用 mean/std。
    """
    out = np.empty_like(x, dtype=np.float32)

    means = []
    stds = []

    for i in range(len(x)):
        win = x[i]

        mean = float(np.mean(win))
        centered = win - mean

        std = float(np.std(centered))
        std = max(std, eps)

        out[i] = centered / std

        means.append(mean)
        stds.append(std)

    return (
        out,
        np.asarray(means),
        np.asarray(stds)
    )


def main():

    raw = mne.io.read_raw_bdf(
        BDF_PATH,
        preload=False,
        verbose="ERROR"
    )

    print("========== BDF ==========")
    print("channels :", raw.info["nchan"])
    print("sfreq    :", raw.info["sfreq"])
    print("names    :", raw.ch_names)

    assert raw.ch_names == EXPECTED_CHANNELS, (
        "\nChannel order mismatch!\n"
        f"Expected: {EXPECTED_CHANNELS}\n"
        f"Actual:   {raw.ch_names}"
    )

    assert raw.info["sfreq"] == ORIGINAL_FS

    # 先取任务开始附近 120 秒做 audit
    start_sec = 180
    duration_sec = 120

    start = int(start_sec * ORIGINAL_FS)
    stop = int((start_sec + duration_sec) * ORIGINAL_FS)

    x = raw.get_data(
        start=start,
        stop=stop
    ).astype(np.float32)

    print("\n========== Raw slice ==========")
    print("shape :", x.shape)
    print("min   :", np.min(x))
    print("max   :", np.max(x))
    print("mean  :", np.mean(x))
    print("std   :", np.std(x))

    # 200 -> 256
    x = resample_signal(
        x,
        ORIGINAL_FS,
        TARGET_FS
    )

    print("\n========== Resampled ==========")
    print("shape :", x.shape)

    # 0.5-40 Hz
    x = filter_eeg(
        x,
        LOWCUT,
        HIGHCUT,
        TARGET_FS
    )

    print("\n========== Filtered ==========")
    print("shape :", x.shape)
    print("min   :", np.min(x))
    print("max   :", np.max(x))
    print("mean  :", np.mean(x))
    print("std   :", np.std(x))

    # [N, 19, 512]
    windows = segment_signal(
        x,
        WINDOW_LEN,
        STRIDE
    )

    print("\n========== Windows ==========")
    print("shape :", windows.shape)

    # Universal normalization
    windows_norm, raw_means, raw_stds = universal_normalize(
        windows
    )

    print("\n========== Universal input ==========")
    print("shape       :", windows_norm.shape)
    print("global mean :", float(np.mean(windows_norm)))
    print("global std  :", float(np.std(windows_norm)))
    print("min         :", float(np.min(windows_norm)))
    print("max         :", float(np.max(windows_norm)))

    print("NaN count   :", int(np.isnan(windows_norm).sum()))
    print("Inf count   :", int(np.isinf(windows_norm).sum()))

    print("\nPer-window mean:")
    print(
        "min =", float(np.min(windows_norm.mean(axis=(1, 2)))),
        "max =", float(np.max(windows_norm.mean(axis=(1, 2))))
    )

    print("\nPer-window std:")
    print(
        "min =", float(np.min(windows_norm.std(axis=(1, 2)))),
        "max =", float(np.max(windows_norm.std(axis=(1, 2))))
    )

    abs_values = np.abs(windows_norm)

    print("\nAbsolute-value percentiles:")
    for p in [50, 90, 95, 99, 99.5, 99.9, 100]:
        print(
            f"p{p:<5}:",
            float(np.percentile(abs_values, p))
        )

    print("\nOriginal window std before normalization:")
    print(
        "min    :", float(np.min(raw_stds)),
        "median :", float(np.median(raw_stds)),
        "max    :", float(np.max(raw_stds))
    )

    print("\n========== RESULT ==========")

    ok = (
        windows_norm.shape[1:] == (19, 512)
        and np.isnan(windows_norm).sum() == 0
        and np.isinf(windows_norm).sum() == 0
        and np.allclose(
            windows_norm.std(axis=(1, 2)),
            1.0,
            atol=1e-4
        )
    )

    print("INPUT AUDIT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()