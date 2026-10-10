from __future__ import annotations
from torch.utils.data import DataLoader
from .dataset import UniversalArtifactDataset
from .eegdenoisenet_adapter import build_eegd_banks
from .ssed_adapter import build_ssed_banks

def build_universal_datasets(project_root,cfg):
    mode=str(cfg['dataset']['mode']).lower()
    banks=build_ssed_banks(project_root,cfg['sources']['ssed']) if mode=='multi' else build_eegd_banks(project_root,cfg['sources']['eegdenoisenet'])
    dcfg=cfg['dataset']
    return tuple(UniversalArtifactDataset(banks[s],s,dcfg) for s in ('train','val','test'))

def build_universal_dataloaders(project_root,cfg):
    train,val,test=build_universal_datasets(project_root,cfg); lcfg=cfg['loader']; bs=int(lcfg.get('batch_size',64)); nw=int(lcfg.get('num_workers',8))
    return (DataLoader(train,batch_size=bs,shuffle=True,num_workers=nw,drop_last=False),DataLoader(val,batch_size=bs,shuffle=False,num_workers=nw),DataLoader(test,batch_size=int(lcfg.get('test_batch_size',64)),shuffle=False,num_workers=nw))
