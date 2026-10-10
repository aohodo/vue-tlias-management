import argparse
from torch.utils.data import DataLoader
from train import load_config
from band2cleanformer.datasets import build_datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_set, val_set, test_set = build_datasets(cfg)
    print("sizes:", len(train_set), len(val_set), len(test_set))
    loader = DataLoader(train_set, batch_size=2, shuffle=False)
    clean, noisy = next(iter(loader))[:2]
    print("clean shape:", tuple(clean.shape))
    print("noisy shape:", tuple(noisy.shape))
    print("clean dtype:", clean.dtype)
    print("noisy dtype:", noisy.dtype)


if __name__ == "__main__":
    main()
