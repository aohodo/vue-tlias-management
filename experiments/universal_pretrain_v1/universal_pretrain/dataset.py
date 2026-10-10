from __future__ import annotations
import numpy as np, torch
from torch.utils.data import Dataset
from .common import normalize_pair, sample_mixture, sample_weighted_key, scale_to_snr, smooth_random_envelope, stable_seed

class UniversalArtifactDataset(Dataset):
    def __init__(self,banks,split,cfg):
        self.banks=banks; self.split=split; self.cfg=dict(cfg)
        self.clean=np.asarray(banks['clean'],np.float32); self.eog=np.asarray(banks['eog'],np.float32); self.emg=np.asarray(banks['emg'],np.float32)
        self.length=int(self.cfg.get(f'{split}_size',0)) or len(self.clean)
        self.seed=int(self.cfg.get('seed',42)); self.seq_len=self.clean.shape[-1]
    def __len__(self): return self.length
    def _rng(self,index):
        if self.split=='train':
            return np.random.default_rng((torch.initial_seed()+index)%2**32)
        return np.random.default_rng(stable_seed(self.seed,self.split,index))
    def _artifact(self,bank,rng):
        a=np.array(bank[int(rng.integers(0,len(bank)))],copy=True)
        if self.cfg.get('random_polarity',True) and rng.random()<0.5: a=-a
        if self.cfg.get('random_shift',True): a=np.roll(a,int(rng.integers(-16,17)),axis=-1)
        if self.cfg.get('temporal_envelope',True): a*=smooth_random_envelope(self.seq_len,rng,self.cfg.get('envelope',{}))[None,:]
        return a
    def __getitem__(self,index):
        rng=self._rng(index); clean=np.array(self.clean[int(rng.integers(0,len(self.clean)))],copy=True)
        kind=sample_weighted_key(self.cfg['sample_weights'],rng)
        artifact=np.zeros_like(clean)
        if kind in {'eog','mixed','near_clean'}: artifact+=self._artifact(self.eog,rng)
        if kind in {'emg','mixed'}: artifact+=self._artifact(self.emg,rng)
        if kind=='identity': noisy=clean.copy()
        else:
            snr=sample_mixture(self.cfg['near_clean_snr_mixture'] if kind=='near_clean' else self.cfg['snr_mixture'],rng)
            noisy=clean+scale_to_snr(clean,artifact,snr)
        clean,noisy=normalize_pair(clean,noisy,self.cfg.get('normalize_mode','noisy_std_centered'))
        return torch.from_numpy(clean).float(),torch.from_numpy(noisy).float()
