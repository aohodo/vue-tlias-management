import argparse
import torch
import yaml
import os

from Data_Preparation.data_prepare_eegdnet import prepare_data

from DataUtils.denoise_dataset import DenoiseDataset

from DDPM import DDPM
from denoising_model_eegdnet import DualBranchDenoisingModel
from utils.data_utils import train

from torch.utils.data import DataLoader, Subset, TensorDataset

from sklearn.model_selection import train_test_split

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument('--device', default='cuda:0', help='Device')
    parser.add_argument('--n_type', type=str, default='EMG', help='noise version')
    args = parser.parse_args()
    print(args)

    path = "config/" + args.config
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    foldername = "./check_points/noise_type_" + args.n_type + "/"
    print('folder:', foldername)
    os.makedirs(foldername, exist_ok=True)

    dataset = DenoiseDataset(name='denoise_dataset', data_root='data', mode='train', test_size=0.1, copy_num=1, lr_db=(-7, 2), seed=114514,type='EMG')
    val_dataset = DenoiseDataset(name='val_denoise_dataset', data_root='data', mode='test', test_size=0.1, copy_num=1, lr_db=(-7, 2), seed=114514,type='EMG')
    
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader=DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader=val_loader

    for b, (noisy, clean) in enumerate(train_loader):
        print(b, noisy.shape, clean.shape)
        break

    base_model = DualBranchDenoisingModel(config['train']['feats']).to(args.device)
    model = DDPM(base_model, config, args.device)

    train(model, config['train'], train_loader, args.device,
          valid_loader=val_loader, valid_epoch_interval=1, foldername=foldername)