





import numpy as np
import matplotlib.pyplot as plt

try:
    import mne
except ImportError:
    raise ImportError("需要先安装 mne：pip install mne")

# =========================================================
# 1. 基本配置：SSED 19 通道顺序
# =========================================================
CHANNEL_NAMES = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6", "O1", "O2"
]

# 代表性通道
REP_CH_EOG = ["Fp1", "F7", "Cz", "O1"]
REP_CH_EMG = ["Fp1", "T3", "Cz", "O1"]


# =========================================================
# 2. 一些基础函数
# =========================================================
def get_channel_indices(channel_names, selected_names):
    return [channel_names.index(ch) for ch in selected_names]


def corr_1d(x, y, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    x = x - x.mean()
    y = y - y.mean()

    denom = np.sqrt((x * x).sum() * (y * y).sum()) + eps
    return float((x * y).sum() / denom)


def batch_channelwise_corr(clean, pred, eps=1e-12):
    """
    clean, pred: [N, C, T]
    return: [N, C]
    """
    clean = clean.astype(np.float64)
    pred = pred.astype(np.float64)

    clean_c = clean - clean.mean(axis=-1, keepdims=True)
    pred_c = pred - pred.mean(axis=-1, keepdims=True)

    num = np.sum(clean_c * pred_c, axis=-1)
    den = np.sqrt(np.sum(clean_c ** 2, axis=-1) * np.sum(pred_c ** 2, axis=-1)) + eps
    return num / den


def compute_channelwise_delta_cc(clean, noisy, denoised):
    """
    平均 ΔCC = mean[ CC(clean, denoised) - CC(clean, noisy) ] over N
    输入: [N, C, T]
    输出: [C]
    """
    cc_noisy = batch_channelwise_corr(clean, noisy)       # [N, C]
    cc_deno = batch_channelwise_corr(clean, denoised)     # [N, C]
    delta_cc = cc_deno - cc_noisy
    return delta_cc.mean(axis=0)


def mse_1d(x, y):
    return float(np.mean((x - y) ** 2))


def select_representative_sample(clean, noisy, denoised, rep_channel_names, channel_names):
    """
    自动选一个“代表性样本”：
    用代表通道上的 MSE reduction 作为评分，
    score = mean( MSE(noisy, clean) - MSE(denoised, clean) )
    分数越大，说明：
    1) 原来确实脏
    2) 去噪后确实改善明显
    """
    rep_idx = get_channel_indices(channel_names, rep_channel_names)
    N = clean.shape[0]

    scores = []
    for i in range(N):
        improvements = []
        for c in rep_idx:
            mse_noisy = mse_1d(noisy[i, c], clean[i, c])
            mse_deno  = mse_1d(denoised[i, c], clean[i, c])
            improvements.append(mse_noisy - mse_deno)
        scores.append(np.mean(improvements))

    return int(np.argmax(scores))


def build_topomap_positions(channel_names):
    """
    使用 standard_1020 获取头皮坐标。
    注意：旧命名 T3/T4/T5/T6 在 montage 中通常对应 T7/T8/P7/P8。
    """
    montage = mne.channels.make_standard_montage("standard_1020")
    ch_pos = montage.get_positions()["ch_pos"]

    name_map = {
        "T3": "T7",
        "T4": "T8",
        "T5": "P7",
        "T6": "P8"
    }

    pos = []
    for ch in channel_names:
        mapped = name_map.get(ch, ch)
        if mapped not in ch_pos:
            raise ValueError(f"通道 {ch} / {mapped} 在 standard_1020 montage 中找不到坐标")
        xyz = ch_pos[mapped]
        pos.append([xyz[0], xyz[1]])  # topomap 只需要 2D
    return np.asarray(pos, dtype=np.float64)


# =========================================================
# 3. 绘图函数：四面板综合图
# =========================================================
def plot_ssed_four_panel(
    clean_eog, noisy_eog, deno_eog,
    clean_emg, noisy_emg, deno_emg,
    fs=256,
    sample_idx_eog=None,
    sample_idx_emg=None,
    channel_names=CHANNEL_NAMES,
    out_path="ssed_four_panel.png",
    dpi=300
):
    """
    输入:
        clean_eog, noisy_eog, deno_eog: [N, C, T]
        clean_emg, noisy_emg, deno_emg: [N, C, T]
    输出:
        保存四面板图
    """

    # ---------- 基本检查 ----------
    for arr_name, arr in {
        "clean_eog": clean_eog,
        "noisy_eog": noisy_eog,
        "deno_eog": deno_eog,
        "clean_emg": clean_emg,
        "noisy_emg": noisy_emg,
        "deno_emg": deno_emg
    }.items():
        if arr.ndim != 3:
            raise ValueError(f"{arr_name} 必须是 [N, C, T]，当前 shape={arr.shape}")

    if clean_eog.shape[1] != len(channel_names):
        raise ValueError("EOG 数据的通道数和 CHANNEL_NAMES 不一致")
    if clean_emg.shape[1] != len(channel_names):
        raise ValueError("EMG 数据的通道数和 CHANNEL_NAMES 不一致")

    # ---------- 自动挑代表性样本 ----------
    if sample_idx_eog is None:
        sample_idx_eog = select_representative_sample(
            clean_eog, noisy_eog, deno_eog,
            rep_channel_names=REP_CH_EOG,
            channel_names=channel_names
        )

    if sample_idx_emg is None:
        sample_idx_emg = select_representative_sample(
            clean_emg, noisy_emg, deno_emg,
            rep_channel_names=REP_CH_EMG,
            channel_names=channel_names
        )

    # ---------- 计算 topomap 数值 ----------
    delta_cc_eog = compute_channelwise_delta_cc(clean_eog, noisy_eog, deno_eog)  # [C]
    delta_cc_emg = compute_channelwise_delta_cc(clean_emg, noisy_emg, deno_emg)  # [C]

    # 统一色标范围，方便比较
    v_abs = max(np.max(np.abs(delta_cc_eog)), np.max(np.abs(delta_cc_emg)))
    vlim = (-v_abs, v_abs)

    # ---------- topomap 坐标 ----------
    pos = build_topomap_positions(channel_names)

    # ---------- 图形总体布局 ----------
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(
        nrows=2, ncols=2,
        height_ratios=[1.4, 1.0],
        width_ratios=[1.0, 1.0],
        hspace=0.28,
        wspace=0.22
    )

    # =====================================================
    # (a) EOG representative case
    # =====================================================
    gs_a = gs[0, 0].subgridspec(4, 1, hspace=0.08)
    rep_idx_eog = get_channel_indices(channel_names, REP_CH_EOG)
    t = np.arange(clean_eog.shape[-1]) / fs

    axes_a = []
    for k, c in enumerate(rep_idx_eog):
        ax = fig.add_subplot(gs_a[k, 0])
        axes_a.append(ax)

        ax.plot(t, clean_eog[sample_idx_eog, c], linewidth=1.3, label="Clean")
        ax.plot(t, noisy_eog[sample_idx_eog, c], linewidth=1.0, alpha=0.85, label="Contaminated")
        ax.plot(t, deno_eog[sample_idx_eog, c], linewidth=1.2, label="CEDAR")

        ax.set_ylabel(channel_names[c], rotation=0, labelpad=22, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if k != len(rep_idx_eog) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")

        if k == 0:
            ax.set_title("(a) EOG representative case", loc="left", fontsize=13, fontweight="bold")
            ax.legend(loc="upper right", ncol=3, fontsize=9, frameon=False)

    # =====================================================
    # (b) EMG representative case
    # =====================================================
    gs_b = gs[0, 1].subgridspec(4, 1, hspace=0.08)
    rep_idx_emg = get_channel_indices(channel_names, REP_CH_EMG)

    axes_b = []
    for k, c in enumerate(rep_idx_emg):
        ax = fig.add_subplot(gs_b[k, 0])
        axes_b.append(ax)

        ax.plot(t, clean_emg[sample_idx_emg, c], linewidth=1.3, label="Clean")
        ax.plot(t, noisy_emg[sample_idx_emg, c], linewidth=1.0, alpha=0.85, label="Contaminated")
        ax.plot(t, deno_emg[sample_idx_emg, c], linewidth=1.2, label="CEDAR")

        ax.set_ylabel(channel_names[c], rotation=0, labelpad=22, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if k != len(rep_idx_emg) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")

        if k == 0:
            ax.set_title("(b) EMG representative case", loc="left", fontsize=13, fontweight="bold")
            ax.legend(loc="upper right", ncol=3, fontsize=9, frameon=False)

    # =====================================================
    # (c) Channel-wise average improvement for EOG
    # =====================================================
    ax_c = fig.add_subplot(gs[1, 0])
    im_c, _ = mne.viz.plot_topomap(
        delta_cc_eog,
        pos,
        axes=ax_c,
        show=False,
        contours=6,
        cmap="RdBu_r",
        vlim=vlim,
        sensors=True,
        names=None
    )
    ax_c.set_title("(c) Channel-wise average improvement for EOG\n(mean ΔCC)", loc="left",
                   fontsize=13, fontweight="bold")
    cbar_c = fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04)
    cbar_c.set_label("ΔCC")

    # =====================================================
    # (d) Channel-wise average improvement for EMG
    # =====================================================
    ax_d = fig.add_subplot(gs[1, 1])
    im_d, _ = mne.viz.plot_topomap(
        delta_cc_emg,
        pos,
        axes=ax_d,
        show=False,
        contours=6,
        cmap="RdBu_r",
        vlim=vlim,
        sensors=True,
        names=None
    )
    ax_d.set_title("(d) Channel-wise average improvement for EMG\n(mean ΔCC)", loc="left",
                   fontsize=13, fontweight="bold")
    cbar_d = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)
    cbar_d.set_label("ΔCC")

    fig.suptitle("Visual and spatial analysis on SSED", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure saved to: {out_path}")
    print(f"Selected EOG sample index: {sample_idx_eog}")
    print(f"Selected EMG sample index: {sample_idx_emg}")


# =========================================================
# 4. 使用示例
# =========================================================

# 假设你的 EOG 结果保存在一个 npz 里
eog_data = np.load("ssed_eog_results.npz", allow_pickle=True)
emg_data = np.load("ssed_emg_results.npz", allow_pickle=True)

# 下面这些 key 按你自己的文件实际情况改
clean_eog = eog_data["clean"]          # [N, 19, T]
noisy_eog = eog_data["noisy"]          # [N, 19, T]
deno_eog  = eog_data["denoised"]       # 或者 eog_data["pred"] / ["cedar"]

clean_emg = emg_data["clean"]
noisy_emg = emg_data["noisy"]
deno_emg  = emg_data["denoised"]

plot_ssed_four_panel(
    clean_eog=clean_eog,
    noisy_eog=noisy_eog,
    deno_eog=deno_eog,
    clean_emg=clean_emg,
    noisy_emg=noisy_emg,
    deno_emg=deno_emg,
    fs=256,   # 按你现在统一后的采样率
    out_path="Fig_SSED_visual_spatial_analysis.png",
    dpi=400
)