import os, argparse
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='dummy_data')
    ap.add_argument('--n', type=int, default=32)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for split, n in [('train', args.n), ('val', max(8, args.n//4)), ('test', max(8, args.n//4))]:
        clean = np.random.randn(n, 19, 512).astype(np.float32)
        noisy = clean + 0.5 * np.random.randn(n, 19, 512).astype(np.float32)
        np.savez_compressed(os.path.join(args.out, split + '.npz'), clean=clean, noisy=noisy)
    print('created:', args.out)

if __name__ == '__main__':
    main()
