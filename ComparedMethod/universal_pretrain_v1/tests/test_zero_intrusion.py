from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from common.metrics import MetricAccumulator


def main():
    clean = torch.randn(3, 4, 512)
    pred = clean.clone()
    acc = MetricAccumulator()
    acc.update(pred, clean)
    result = acc.compute()
    assert result["cc"] > 0.99999
    assert result["rrmse_t"] < 1e-7
    assert result["rrmse_f"] < 1e-7
    assert result["snr"] > 100
    for name in (
        "denoisemamba_single.yaml",
        "denoisemamba_multi.yaml",
        "band2cleanformer_single.yaml",
        "band2cleanformer_multi.yaml",
        "astinet_multi.yaml",
    ):
        assert (HERE / "configs" / name).is_file()
    print("PASS: zero-intrusive comparison harness tests")


if __name__ == "__main__":
    main()
