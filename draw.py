import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import pearsonr

# ----------------------------
# CONFIG
# ----------------------------
RAW_PATH = "EEG_clean_SSVEP.npy"
DEN_PATH = "EEG_denoised_SSVEP.npy"

SAVE_DIR = "ssvep_cc_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ----------------------------
# LOAD DATA
# ----------------------------
X_raw = np.load(RAW_PATH)   # (N, C, T)
X_den = np.load(DEN_PATH)   # (N, C, T)
print(X_raw.shape,X_den.shape)
assert X_raw.shape == X_den.shape
N, C, T = X_raw.shape

print(f"[INFO] Loaded data: N={N}, C={C}, T={T}")

# ============================================================
# PART 1: Trial × Channel Pearson Correlation
# ============================================================

# cc: (N, C)
cc_nc = np.zeros((N, C))

for n in range(N):
    for c in range(C):
        r, _ = pearsonr(X_raw[n, c], X_den[n, c])
        cc_nc[n, c] = r

print("[INFO] CC computed: shape =", cc_nc.shape)

# ============================================================
# PART 2: Channel-wise statistics
# ============================================================

cc_ch_mean = cc_nc.mean(axis=0)
cc_ch_std  = cc_nc.std(axis=0)

for c in range(C):
    print(f"Channel {c:02d}: CC = {cc_ch_mean[c]:.3f} ± {cc_ch_std[c]:.3f}")

# ============================================================
# PART 3: Visualization
# ============================================================

# --- 3.1 Channel-wise bar plot ---
plt.figure(figsize=(10,4))
plt.bar(np.arange(C), cc_ch_mean, yerr=cc_ch_std)
plt.ylim(-1, 1)
plt.xlabel("Channel index")
plt.ylabel("Pearson CC (Raw vs Denoised)")
plt.title("Channel-wise time-domain correlation")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "channelwise_cc_bar.png"), dpi=300)
plt.close()

# --- 3.2 Boxplot across trials for each channel ---
plt.figure(figsize=(10,4))
plt.boxplot([cc_nc[:, c] for c in range(C)], showfliers=False)
plt.ylim(-1, 1)
plt.xlabel("Channel index")
plt.ylabel("Pearson CC")
plt.title("Trial-level CC distribution per channel")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "channelwise_cc_boxplot.png"), dpi=300)
plt.close()

# --- 3.3 Global CC distribution ---
plt.figure(figsize=(4,4))
plt.hist(cc_nc.flatten(), bins=50, range=(-1,1))
plt.xlabel("Pearson CC")
plt.ylabel("Count")
plt.title("Global CC distribution (all trials × channels)")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "global_cc_hist.png"), dpi=300)
plt.close()

# ============================================================
# PART 4: Summary numbers (paper-ready)
# ============================================================

print("\n[SUMMARY]")
print(f"Global CC (mean ± std): {cc_nc.mean():.3f} ± {cc_nc.std():.3f}")
print(f"Median CC: {np.median(cc_nc):.3f}")
print(f"5th percentile CC: {np.percentile(cc_nc, 5):.3f}")
print(f"95th percentile CC: {np.percentile(cc_nc, 95):.3f}")

print("[DONE] CC results saved to:", SAVE_DIR)
