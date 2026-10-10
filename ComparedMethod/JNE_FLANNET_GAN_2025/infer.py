import argparse, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from flanet.data.datasets import build_dataset
from flanet.models.flanet import FLANetGenerator
from flanet.utils.metrics import summarize_metrics
from flanet.utils.misc import load_config, ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/ssed_emg.yaml')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='predictions.npz')
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device(cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    _, _, test_set = build_dataset(cfg['data'])
    loader = DataLoader(test_set, batch_size=cfg['train'].get('batch_size', 128), shuffle=False)
    mcfg = cfg['model']
    G = FLANetGenerator(in_ch=mcfg.get('in_ch', 19), seq_len=mcfg.get('seq_len', 512),
                        base_channels=mcfg.get('base_channels', 64), fs=mcfg.get('fs', 256),
                        ssafe_blocks=mcfg.get('ssafe_blocks', 3), heads=mcfg.get('heads', 4),
                        dropout=0.0).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    G.load_state_dict(ckpt['G'])
    G.eval()
    cleans, noisys, preds = [], [], []
    with torch.no_grad():
        for clean, noisy in loader:
            pred = G(noisy.to(device)).cpu()
            cleans.append(clean); noisys.append(noisy); preds.append(pred)
    clean = torch.cat(cleans, 0).numpy()
    noisy = torch.cat(noisys, 0).numpy()
    pred = torch.cat(preds, 0).numpy()
    ensure_dir(os.path.dirname(args.out) or '.')
    np.savez_compressed(args.out, clean=clean, noisy=noisy, denoised=pred)
    print('saved:', args.out)
    print(summarize_metrics(pred, clean))

if __name__ == '__main__':
    main()
