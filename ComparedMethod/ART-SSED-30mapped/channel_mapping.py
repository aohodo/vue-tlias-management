from __future__ import annotations

import torch

# SSED 19-channel order used by SSEDMutiChDataset.py
SSED19 = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]

# 30-channel template used by the ART paper/code family.
ART30 = [
    "FP1", "FP2",
    "F7", "F3", "Fz", "F4", "F8",
    "FT7", "FC3", "FCz", "FC4", "FT8",
    "T3", "C3", "Cz", "C4", "T4",
    "TP7", "CP3", "CPz", "CP4", "TP8",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "Oz", "O2",
]

SSED_INDEX = {ch: i for i, ch in enumerate(SSED19)}
ART_INDEX = {ch: i for i, ch in enumerate(ART30)}
REAL_19_IN_ART30 = [ART_INDEX[ch] for ch in SSED19]


def _get(x: torch.Tensor, name: str) -> torch.Tensor:
    return x[:, SSED_INDEX[name], :]


def map_19_to_30(x: torch.Tensor) -> torch.Tensor:
    """Map SSED [B, 19, T] signals to ART-template [B, 30, T] signals.

    Existing SSED electrodes are copied into the 30-channel ART template.
    Missing electrodes are estimated by neighboring-channel averages. This is
    intended only for feeding ART with a channel layout closer to its original
    30-channel setting. Metrics should still be computed on the original 19
    SSED channels after selecting them back with ``select_19_from_30``.
    """
    if x.ndim != 3 or x.shape[1] != 19:
        raise ValueError(f"Expected input shape [B, 19, T], got {tuple(x.shape)}")

    bsz, _, tlen = x.shape
    y = x.new_zeros(bsz, 30, tlen)

    # Copy available channels.
    for ch in SSED19:
        y[:, ART_INDEX[ch], :] = _get(x, ch)

    # Estimate missing intermediate electrodes from neighbors.
    y[:, ART_INDEX["FT7"], :] = 0.5 * (_get(x, "F7") + _get(x, "T3"))
    y[:, ART_INDEX["FT8"], :] = 0.5 * (_get(x, "F8") + _get(x, "T4"))

    y[:, ART_INDEX["FC3"], :] = 0.5 * (_get(x, "F3") + _get(x, "C3"))
    y[:, ART_INDEX["FC4"], :] = 0.5 * (_get(x, "F4") + _get(x, "C4"))
    y[:, ART_INDEX["FCz"], :] = 0.5 * (_get(x, "Fz") + _get(x, "Cz"))

    y[:, ART_INDEX["CP3"], :] = 0.5 * (_get(x, "C3") + _get(x, "P3"))
    y[:, ART_INDEX["CP4"], :] = 0.5 * (_get(x, "C4") + _get(x, "P4"))
    y[:, ART_INDEX["CPz"], :] = 0.5 * (_get(x, "Cz") + _get(x, "Pz"))

    y[:, ART_INDEX["TP7"], :] = 0.5 * (_get(x, "T3") + _get(x, "T5"))
    y[:, ART_INDEX["TP8"], :] = 0.5 * (_get(x, "T4") + _get(x, "T6"))

    y[:, ART_INDEX["Oz"], :] = 0.5 * (_get(x, "O1") + _get(x, "O2"))

    return y


def select_19_from_30(x: torch.Tensor) -> torch.Tensor:
    """Select original SSED channels from ART-template [B, 30, T] output.

    Returns [B, 19, T] in the original SSED channel order.
    """
    if x.ndim != 3 or x.shape[1] != 30:
        raise ValueError(f"Expected input shape [B, 30, T], got {tuple(x.shape)}")
    idx = torch.tensor(REAL_19_IN_ART30, device=x.device, dtype=torch.long)
    return x.index_select(dim=1, index=idx)
