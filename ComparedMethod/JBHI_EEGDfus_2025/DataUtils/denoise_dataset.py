import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import scipy.io as sio
import torch
from torch.utils.data import Dataset
import os
import re
from .generate_data import generate_data, generate_data_EOG, generate_data_EMG

class DenoiseDataset(Dataset):
    '''
    Author Siyue Liang，Chenyu Hu
    '''
    def __init__(   
                self, 
                name:str,
                data_root:str,
                seed:int,
                mode:str,
                test_size:float,
                copy_num:int,
                lr_db:tuple,
                type='Mixed',
                output_dir='./OUTPUT',
                ):
        
                ##数据集可选信息
        super(DenoiseDataset,self).__init__()
        self.data_root = data_root
        self.test_size = test_size
        self.copy_num = copy_num
        self.lr_db = lr_db
        self.mode = mode
        self.seed = seed
        self.type = type

        self.name=name 
        self.output_dir=output_dir

        self.data, self.label = self.get_data()
        b,c,s=self.data.shape  # (batch, channel, sample)
        # self.data=self.data.reshape([-1,4,s//4])
        # self.label=self.label.reshape([-1,4,s//4])
        # print(self.data.shape)

    def get_data(self):
        if self.type == 'Mixed':
            data_train, label_train, data_test, label_test = generate_data(data_root=self.data_root, test_size=self.test_size, copy_num=self.copy_num, lr_db=self.lr_db, seed=self.seed)
        elif self.type == 'EOG':
            data_train, label_train, data_test, label_test = generate_data_EOG(data_root=self.data_root, test_size=self.test_size, copy_num=self.copy_num, lr_db=self.lr_db, seed=self.seed)
        elif self.type == 'EMG':
            data_train, label_train, data_test, label_test = generate_data_EMG(data_root=self.data_root, test_size=self.test_size, copy_num=self.copy_num, lr_db=self.lr_db, seed=self.seed)

        # # 最大最小归一化：(x-min)/(max-min) -> (0, 1)
        # min_data_train = np.min(data_train, axis=-1)[:, np.newaxis]
        # max_data_train = np.max(data_train, axis=-1)[:, np.newaxis]
        # data_train = (data_train - min_data_train) / (max_data_train - min_data_train)
        # data_train = data_train * 2 - 1  # (0, 1) -> (-1, 1)

        # min_label_train = np.min(label_train, axis=-1)[:, np.newaxis]
        # max_label_train = np.max(label_train, axis=-1)[:, np.newaxis]
        # label_train = (label_train - min_label_train) / (max_label_train - min_label_train)
        # label_train = label_train * 2 - 1  # (0, 1) -> (-1, 1)

        # min_data_test = np.min(data_test, axis=-1)[:, np.newaxis]
        # max_data_test = np.max(data_test, axis=-1)[:, np.newaxis]
        # data_test = (data_test - min_data_test) / (max_data_test - min_data_test)
        # data_test = data_test * 2 - 1  # (0, 1) -> (-1, 1)
        
        # min_label_test = np.min(label_test, axis=-1)[:, np.newaxis]
        # max_label_test = np.max(label_test, axis=-1)[:, np.newaxis]
        # label_test = (label_test - min_label_test) / (max_label_test - min_label_test)
        # label_test = label_test * 2 - 1  # (0, 1) -> (-1, 1)

        data_train = data_train.astype(np.float32)
        label_train = label_train.astype(np.float32)
        data_test = data_test.astype(np.float32)
        label_test = label_test.astype(np.float32)

        data_train = torch.from_numpy(data_train)
        label_train = torch.from_numpy(label_train)
        data_test = torch.from_numpy(data_test)
        label_test = torch.from_numpy(label_test)

        data_train = data_train.unsqueeze(1)
        label_train = label_train.unsqueeze(1)
        data_test = data_test.unsqueeze(1)
        label_test = label_test.unsqueeze(1)

        if self.mode == 'train':
            data = data_train
            label = label_train
        elif self.mode == 'test':
            data = data_test
            label = label_test

        return data, label


    def __len__(self):
        if len(self.data) != len(self.label):
            raise ValueError("data and label must have the same length")
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], self.label[index]
    

if __name__ == '__main__':


    dataset = DenoiseDataset(name='denoise_dataset', data_root='Data', mode='train', test_size=0.1, copy_num=1, lr_db=(-7, -2), seed=114514)
    dataloader = DataLoader(dataset, batch_size=10, shuffle=True, num_workers=0)
    for i, (data, label) in enumerate(dataloader):
        # print(i, data.shape, label.shape)
        if i == 9:
            break
    # print(len(dataset))
    dataset = DenoiseDataset(name='denoise_dataset', data_root='Data', mode='test', test_size=0.1, copy_num=1, lr_db=(-7, -2), seed=114514)
    dataloader = DataLoader(dataset, batch_size=10, shuffle=False, num_workers=0)
    for i, (data, label) in enumerate(dataloader):
        # print(data.shape)
        if i==9:
            break
    # print(len(dataset))