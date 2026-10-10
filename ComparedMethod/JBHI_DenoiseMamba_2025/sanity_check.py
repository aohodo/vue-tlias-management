import torch

from denoisemamba_reproduction.denoisemamba.models.denoisemamba import DenoiseMamba
from denoisemamba_reproduction.denoisemamba.utils.metrics import compute_all_metrics


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = DenoiseMamba(in_channels=19, out_channels=19, base_dim=16, dropout=0.1, ssd_backend="fallback")
    noisy = torch.randn(2, 19, 512)
    clean = torch.randn(2, 19, 512)
    pred = model(noisy)
    assert pred.shape == clean.shape, (pred.shape, clean.shape)
    loss = torch.nn.functional.mse_loss(pred, clean)
    loss.backward()
    metrics = compute_all_metrics(pred.detach(), clean)
    print("forward/backward OK")
    print("output shape:", tuple(pred.shape))
    print("metrics:", metrics)


if __name__ == "__main__":
    main()
