from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]

OUT_DIR = (
    ROOT
    / "experiments"
    / "kaya2018_zero_shot"
    / "outputs"
    / "zero_shot_epoch80"
)

NPZ_PATH = OUT_DIR / "sub1_run0_epoch80_0_full.npz"
AUDIT_CSV = OUT_DIR / "sub1_run0_epoch80_0_full_mi_audit.csv"

OUTPUT_SUMMARY = OUT_DIR / "sub1_run0_epoch80_0_full_eegconformer_3class_summary.csv"
OUTPUT_FOLDS = OUT_DIR / "sub1_run0_epoch80_0_full_eegconformer_3class_folds.csv"
OUTPUT_OOF = OUT_DIR / "sub1_run0_epoch80_0_full_eegconformer_3class_oof.csv"
OUTPUT_CONFUSION = OUT_DIR / "sub1_run0_epoch80_0_full_eegconformer_3class_confusion.csv"
OUTPUT_TXT = OUT_DIR / "sub1_run0_epoch80_0_full_eegconformer_3class.txt"

FS = 256
TASK_START_SEC = 0.0
TASK_END_SEC = 1.0

N_FOLDS = 5
EPOCHS = 100
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
BASE_SEED = 20260811

CLASS_NAMES = (
    "left_hand",
    "right_hand",
    "passive",
)

LABEL_MAP = {
    "left_hand": 0,
    "right_hand": 1,
    "passive": 2,
}

SIGNAL_KEYS = {
    "raw": "processed_input_v",
    "direct": "direct_ola_centered_v",
    "sample": "sample_ola_centered_v",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_events():
    df = pd.read_csv(AUDIT_CSV)

    events = (
        df[
            (df["signal"] == "raw")
            & (df["condition"].isin(CLASS_NAMES))
        ][
            [
                "event_index",
                "onset",
                "condition",
            ]
        ]
        .drop_duplicates(subset=["event_index"])
        .sort_values("onset")
        .reset_index(drop=True)
    )

    if len(events) == 0:
        raise RuntimeError("No 3-class MI/passive events found.")

    events["label"] = (
        events["condition"]
        .map(LABEL_MAP)
        .astype(np.int64)
    )

    return events


def extract_epochs(continuous, events):
    start_offset = int(round(TASK_START_SEC * FS))
    end_offset = int(round(TASK_END_SEC * FS))
    n_times = end_offset - start_offset

    epochs = []
    keep_rows = []

    for row_idx, row in events.iterrows():
        onset_sample = int(round(float(row["onset"]) * FS))
        start = onset_sample + start_offset
        end = onset_sample + end_offset

        if start < 0 or end > continuous.shape[-1]:
            continue

        epoch = continuous[:, start:end]

        if epoch.shape != (19, n_times):
            continue

        if not np.all(np.isfinite(epoch)):
            continue

        # Fixed physical-unit conversion only.
        epoch_uv = epoch.astype(np.float32) * 1e6

        epochs.append(epoch_uv)
        keep_rows.append(row_idx)

    if not epochs:
        raise RuntimeError("No valid epochs extracted.")

    X = np.stack(epochs, axis=0)
    kept = events.loc[keep_rows].reset_index(drop=True)
    y = kept["label"].to_numpy(dtype=np.int64)

    return X, y, kept


def make_chronological_folds(n_trials, n_folds=N_FOLDS):
    indices = np.arange(n_trials)
    chunks = np.array_split(indices, n_folds)
    folds = []

    for fold_id, test_idx in enumerate(chunks):
        train_mask = np.ones(n_trials, dtype=bool)
        train_mask[test_idx] = False
        train_idx = indices[train_mask]
        folds.append((fold_id, train_idx, test_idx))

    return folds


def validate_folds(y, folds):
    expected = {0, 1, 2}

    for fold_id, train_idx, test_idx in folds:
        if set(np.unique(y[train_idx]).tolist()) != expected:
            raise RuntimeError(
                f"Fold {fold_id}: training split missing class."
            )
        if set(np.unique(y[test_idx]).tolist()) != expected:
            raise RuntimeError(
                f"Fold {fold_id}: test split missing class."
            )


class PatchEmbedding(nn.Module):
    """
    EEG-Conformer-style convolutional tokenizer:
    temporal convolution -> spatial convolution -> pooling -> token projection.
    """

    def __init__(
        self,
        channels=19,
        emb_size=40,
        dropout=0.5,
    ):
        super().__init__()

        self.shallow = nn.Sequential(
            nn.Conv2d(
                1,
                emb_size,
                kernel_size=(1, 25),
                padding=(0, 12),
                bias=False,
            ),
            nn.Conv2d(
                emb_size,
                emb_size,
                kernel_size=(channels, 1),
                bias=False,
            ),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.AvgPool2d(
                kernel_size=(1, 4),
                stride=(1, 4),
            ),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # [B, 1, C, T] -> [B, E, 1, T']
        x = self.shallow(x)
        # -> [B, T', E]
        x = x.squeeze(2).transpose(1, 2)
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        emb_size=40,
        num_heads=5,
        ff_mult=4,
        dropout=0.3,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=emb_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(emb_size)
        self.ff = nn.Sequential(
            nn.Linear(
                emb_size,
                emb_size * ff_mult,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                emb_size * ff_mult,
                emb_size,
            ),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        q = self.norm1(x)
        attn_out, _ = self.attn(
            q,
            q,
            q,
            need_weights=False,
        )
        x = x + self.drop1(attn_out)

        x = x + self.drop2(
            self.ff(
                self.norm2(x)
            )
        )

        return x


class EEGConformer(nn.Module):
    """
    Compact EEG-Conformer-style model for 19 x 256 EEG.

    Kept deliberately small for single-subject data:
    - embedding size: 40
    - transformer blocks: 2
    - attention heads: 5
    """

    def __init__(
        self,
        channels=19,
        n_classes=3,
        emb_size=40,
        depth=2,
        num_heads=5,
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            channels=channels,
            emb_size=emb_size,
            dropout=0.5,
        )

        self.encoder = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    emb_size=emb_size,
                    num_heads=num_heads,
                    ff_mult=4,
                    dropout=0.3,
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(emb_size)

        self.classifier = nn.Sequential(
            nn.Linear(
                emb_size,
                64,
            ),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(
                64,
                n_classes,
            ),
        )

    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.encoder(x)
        x = self.norm(x)

        # Global temporal token average.
        x = x.mean(dim=1)

        return self.classifier(x)


def class_weights(y_train, device):
    counts = np.bincount(
        y_train,
        minlength=len(CLASS_NAMES),
    ).astype(np.float64)

    if np.any(counts == 0):
        raise RuntimeError(
            f"Training split missing class: {counts.tolist()}"
        )

    weights = counts.sum() / (len(CLASS_NAMES) * counts)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


def train_one_fold(
    X,
    y,
    train_idx,
    test_idx,
    fold_seed,
    device,
):
    set_seed(fold_seed)

    X_train = torch.from_numpy(
        X[train_idx, None, :, :]
    ).float()
    y_train = torch.from_numpy(
        y[train_idx]
    ).long()

    X_test = torch.from_numpy(
        X[test_idx, None, :, :]
    ).float()
    y_test = torch.from_numpy(
        y[test_idx]
    ).long()

    generator = torch.Generator()
    generator.manual_seed(fold_seed)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )

    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = EEGConformer(
        channels=X.shape[1],
        n_classes=len(CLASS_NAMES),
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights(
            y[train_idx],
            device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    model.train()

    for _ in range(EPOCHS):
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

        scheduler.step()

    model.eval()

    preds = []
    probs = []

    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device, non_blocking=True)

            logits = model(xb)
            prob = torch.softmax(logits, dim=1)

            preds.append(
                torch.argmax(
                    prob,
                    dim=1,
                )
                .cpu()
                .numpy()
            )
            probs.append(
                prob.cpu().numpy()
            )

    pred = np.concatenate(preds).astype(np.int64)
    prob = np.concatenate(probs).astype(np.float64)

    return pred, prob


def summarize(y_true, pred):
    recalls = recall_score(
        y_true,
        pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                pred,
            )
        ),
        "kappa": float(
            cohen_kappa_score(
                y_true,
                pred,
            )
        ),
        "recall_left_hand": float(recalls[0]),
        "recall_right_hand": float(recalls[1]),
        "recall_passive": float(recalls[2]),
    }


def mcnemar_exact(y_true, pred_a, pred_b):
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true

    a_only = int(
        np.sum(
            correct_a
            & (~correct_b)
        )
    )
    b_only = int(
        np.sum(
            (~correct_a)
            & correct_b
        )
    )

    discordant = a_only + b_only

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                min(a_only, b_only),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    return {
        "raw_only_correct": a_only,
        "denoised_only_correct": b_only,
        "discordant": discordant,
        "p_value": p_value,
    }


def confusion_rows(signal_name, y_true, pred):
    cm = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1, 2],
    )

    rows = []

    for true_idx, true_name in enumerate(CLASS_NAMES):
        for pred_idx, pred_name in enumerate(CLASS_NAMES):
            rows.append(
                {
                    "signal": signal_name,
                    "true_class": true_name,
                    "pred_class": pred_name,
                    "count": int(cm[true_idx, pred_idx]),
                }
            )

    return rows


def main():
    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 100)
    print("KAYA2018 SUB-1: EEGCONFORMER 3-CLASS MI")
    print("=" * 100)
    print("classes     : left_hand / right_hand / passive")
    print("device      :", device)
    print("task window : [0, 1) s")
    print("input       : 19 x 256")
    print("scale       : volts -> microvolts only")
    print("CV          : 5-fold chronological blocked")
    print("epochs/fold :", EPOCHS)
    print("model       : compact EEG-Conformer-style (E=40, depth=2, heads=5)")

    events = load_events()

    npz = np.load(
        NPZ_PATH,
        allow_pickle=False,
    )

    X_by_signal = {}
    common_events = None
    common_y = None

    for signal_name, key in SIGNAL_KEYS.items():
        if key not in npz.files:
            raise RuntimeError(
                f"Missing NPZ key: {key}"
            )

        continuous = np.asarray(
            npz[key],
            dtype=np.float64,
        )

        X, y, kept_events = extract_epochs(
            continuous,
            events,
        )

        if common_events is None:
            common_events = kept_events
            common_y = y
        else:
            if not np.array_equal(
                kept_events["event_index"].to_numpy(),
                common_events["event_index"].to_numpy(),
            ):
                raise RuntimeError(
                    f"{signal_name}: event alignment mismatch."
                )
            if not np.array_equal(
                y,
                common_y,
            ):
                raise RuntimeError(
                    f"{signal_name}: labels mismatch."
                )

        X_by_signal[signal_name] = X

        counts = np.bincount(
            y,
            minlength=len(CLASS_NAMES),
        )

        print(
            f"{signal_name:7s}: X={X.shape}, "
            f"left={counts[0]}, right={counts[1]}, passive={counts[2]}"
        )

    y = common_y
    events = common_events

    folds = make_chronological_folds(
        len(y),
        N_FOLDS,
    )
    validate_folds(
        y,
        folds,
    )

    predictions = {}
    probabilities = {}
    fold_rows = []
    summary_rows = []
    confusion_all_rows = []

    print()
    print("=" * 100)
    print("OOF RESULTS")
    print("=" * 100)

    for signal_name in (
        "raw",
        "direct",
        "sample",
    ):
        X = X_by_signal[signal_name]

        oof_pred = np.full(
            len(y),
            -1,
            dtype=np.int64,
        )
        oof_prob = np.full(
            (len(y), len(CLASS_NAMES)),
            np.nan,
            dtype=np.float64,
        )

        signal_fold_rows = []

        for fold_id, train_idx, test_idx in folds:
            fold_seed = (
                BASE_SEED
                + fold_id * 100
            )

            pred, prob = train_one_fold(
                X,
                y,
                train_idx,
                test_idx,
                fold_seed,
                device,
            )

            oof_pred[test_idx] = pred
            oof_prob[test_idx] = prob

            metrics = summarize(
                y[test_idx],
                pred,
            )

            row = {
                "signal": signal_name,
                "fold": fold_id,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                **metrics,
            }

            signal_fold_rows.append(row)
            fold_rows.append(row)

            print(
                f"{signal_name.upper():7s} fold {fold_id} | "
                f"BAcc={metrics['balanced_accuracy']:.4f} | "
                f"Acc={metrics['accuracy']:.4f} | "
                f"Kappa={metrics['kappa']:.4f} | "
                f"Recall L/R/P="
                f"{metrics['recall_left_hand']:.3f}/"
                f"{metrics['recall_right_hand']:.3f}/"
                f"{metrics['recall_passive']:.3f}"
            )

        if np.any(oof_pred < 0):
            raise RuntimeError(
                f"{signal_name}: incomplete OOF predictions."
            )

        predictions[signal_name] = oof_pred
        probabilities[signal_name] = oof_prob

        overall = summarize(
            y,
            oof_pred,
        )

        signal_fold_df = pd.DataFrame(
            signal_fold_rows
        )

        summary_rows.append(
            {
                "signal": signal_name,
                "n_trials": len(y),
                **overall,
                "fold_balanced_accuracy_mean": float(
                    signal_fold_df[
                        "balanced_accuracy"
                    ].mean()
                ),
                "fold_balanced_accuracy_std": float(
                    signal_fold_df[
                        "balanced_accuracy"
                    ].std(ddof=1)
                ),
            }
        )

        confusion_all_rows.extend(
            confusion_rows(
                signal_name,
                y,
                oof_pred,
            )
        )

        print(
            f"{signal_name.upper():7s} OOF | "
            f"Acc={overall['accuracy']:.4f} | "
            f"BAcc={overall['balanced_accuracy']:.4f} | "
            f"Kappa={overall['kappa']:.4f} | "
            f"Recall L/R/P="
            f"{overall['recall_left_hand']:.3f}/"
            f"{overall['recall_right_hand']:.3f}/"
            f"{overall['recall_passive']:.3f} | "
            f"fold BAcc="
            f"{signal_fold_df['balanced_accuracy'].mean():.4f}"
            f"±{signal_fold_df['balanced_accuracy'].std(ddof=1):.4f}"
        )
        print()

    print("=" * 100)
    print("PAIRED OOF COMPARISON")
    print("=" * 100)

    raw_bacc = balanced_accuracy_score(
        y,
        predictions["raw"],
    )

    comparison_rows = []

    for den_signal in (
        "direct",
        "sample",
    ):
        den_bacc = balanced_accuracy_score(
            y,
            predictions[den_signal],
        )

        mc = mcnemar_exact(
            y,
            predictions["raw"],
            predictions[den_signal],
        )

        row = {
            "comparison": f"{den_signal}_vs_raw",
            "balanced_accuracy_delta": float(
                den_bacc - raw_bacc
            ),
            **mc,
        }

        comparison_rows.append(row)

        print(
            f"{den_signal.upper():7s} vs RAW | "
            f"ΔBAcc={row['balanced_accuracy_delta']:+.4f} | "
            f"RAW-only correct={mc['raw_only_correct']:3d} | "
            f"{den_signal.upper()}-only correct="
            f"{mc['denoised_only_correct']:3d} | "
            f"McNemar p={mc['p_value']:.6f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(fold_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    confusion_df = pd.DataFrame(confusion_all_rows)

    summary_df.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    fold_df.to_csv(
        OUTPUT_FOLDS,
        index=False,
    )

    confusion_df.to_csv(
        OUTPUT_CONFUSION,
        index=False,
    )

    oof_df = events[
        [
            "event_index",
            "onset",
            "condition",
        ]
    ].copy()

    oof_df["label"] = y

    for signal_name in (
        "raw",
        "direct",
        "sample",
    ):
        oof_df[
            f"{signal_name}_pred"
        ] = predictions[signal_name]

        for class_idx, class_name in enumerate(CLASS_NAMES):
            oof_df[
                f"{signal_name}_prob_{class_name}"
            ] = probabilities[signal_name][:, class_idx]

        oof_df[
            f"{signal_name}_correct"
        ] = (
            predictions[signal_name] == y
        ).astype(np.int64)

    oof_df.to_csv(
        OUTPUT_OOF,
        index=False,
    )

    text = [
        "KAYA2018 SUB-1 EEGCONFORMER 3-CLASS CLASSIFICATION",
        "",
        "Classes:",
        "- left_hand",
        "- right_hand",
        "- passive",
        "",
        "Protocol:",
        "- input: 19 x 256 samples",
        "- epoch: [0, 1) s from event onset",
        "- physical scale: volts converted to microvolts only",
        "- model: compact EEG-Conformer-style network",
        "- embedding=40, transformer depth=2, attention heads=5",
        "- 5-fold chronological blocked CV",
        "- fixed 100 epochs per fold",
        "- same event set and fold boundaries for RAW, DIRECT, SAMPLE",
        "",
        "Summary:",
        summary_df.to_string(index=False),
        "",
        "Paired OOF comparison:",
        comparison_df.to_string(index=False),
        "",
        "Confusion counts:",
        confusion_df.to_string(index=False),
        "",
        "Interpretation:",
        "- compare against EEGNet using the identical three-class protocol.",
        "- improvement supports downstream task separability under a stronger nonlinear decoder.",
        "- unchanged performance supports semantic preservation.",
        "- classification results must still be interpreted jointly with ERD/ERS preservation.",
    ]

    OUTPUT_TXT.write_text(
        "\n".join(text),
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print("SAVED")
    print("=" * 100)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_FOLDS)
    print(OUTPUT_OOF)
    print(OUTPUT_CONFUSION)
    print(OUTPUT_TXT)


if __name__ == "__main__":
    main()
