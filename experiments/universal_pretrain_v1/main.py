#!/usr/bin/env python3
from pathlib import Path
import argparse,sys,yaml
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from universal_pretrain.factory import build_universal_dataloaders
from models_new.denoising_model_eegdnet import DualBranchDenoisingModel
from utils.model_utils.trainner import train_model

def main():
 p=argparse.ArgumentParser(); p.add_argument('--config',default=str(Path(__file__).with_name('universal_multi_v1.yaml'))); p.add_argument('--check-only',action='store_true'); a=p.parse_args()
 cfg=yaml.safe_load(open(a.config,encoding='utf-8')); tr,va,te=build_universal_dataloaders(str(ROOT),cfg)
 print('dataset sizes',len(tr.dataset),len(va.dataset),len(te.dataset)); x,y=next(iter(tr)); print('batch',x.shape,y.shape)
 if a.check_only:return
 tc=dict(cfg['training']); tc['device']=f"cuda:{tc.get('gpu',0)}"; tc['checkpoint_path']=str((ROOT/tc['checkpoint_path']).resolve()); Path(tc['checkpoint_path']).mkdir(parents=True,exist_ok=True)
 model=DualBranchDenoisingModel(int(cfg['dataset']['channels']),int(cfg['model'].get('features',64)))
 train_model(0,tc,model,tr,va,te)
if __name__=='__main__': main()
