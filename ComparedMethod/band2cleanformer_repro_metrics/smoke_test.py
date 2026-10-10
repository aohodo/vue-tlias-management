import torch
from torch.utils.data import TensorDataset, DataLoader

from band2cleanformer.models import ChannelSharedBand2CleanFormer


def main():
    clean = torch.randn(2, 4, 128)
    noisy = clean + 0.1 * torch.randn_like(clean)
    loader = DataLoader(TensorDataset(clean, noisy), batch_size=1)
    model = ChannelSharedBand2CleanFormer(
        sample_rate=128,
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        max_len=512,
    )
    for clean_b, noisy_b in loader:
        out = model(noisy_b)
        print("clean:", clean_b.shape, "noisy:", noisy_b.shape, "out:", out.shape)
        loss = torch.mean((out - clean_b) ** 2)
        loss.backward()
        print("loss:", float(loss))
        break


if __name__ == "__main__":
    main()
