import torch
import torch

def get_SSED_MultiChannel_dataset(config):
    # to do list
    # 1.将所有的配置写入config.yaml,而不是写死在数据集
    
    # 2.获得NOS 和 EEG


    X_train = torch.FloatTensor(NOS_train_data)
    y_train = torch.FloatTensor(EEG_train_data)

    X_val = torch.FloatTensor(NOS_val_data)
    y_val = torch.FloatTensor(EEG_val_data)

    X_test = torch.FloatTensor(NOS_test_data)
    y_test = torch.FloatTensor(EEG_test_data)

    train_set = TensorDataset(y_train, X_train)
    val_set = TensorDataset(y_val, X_val)
    test_set = TensorDataset(y_test, X_test)

    return train_set, val_set, test_set