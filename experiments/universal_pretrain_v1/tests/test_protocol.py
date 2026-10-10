import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; EXP=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(EXP)]
import numpy as np
from universal_pretrain.split_manifest import SSED_EOG_SEED_3407_8_1_1
from universal_pretrain.channel_schema import CANONICAL_SSED_CHANNELS,permutation_to_canonical
from universal_pretrain.dataset import UniversalArtifactDataset

def main():
 SSED_EOG_SEED_3407_8_1_1.validate(54)
 assert permutation_to_canonical(CANONICAL_SSED_CHANNELS)==tuple(range(19))
 rng=np.random.default_rng(1); banks={k:rng.normal(size=(12,19,512)).astype('float32') for k in ('clean','eog','emg')}
 cfg={'seed':42,'sample_weights':{'eog':.3,'emg':.25,'mixed':.2,'near_clean':.15,'identity':.1},'snr_mixture':[[1,-2,6]],'near_clean_snr_mixture':[[1,12,25]],'normalize_mode':'noisy_std_centered','temporal_envelope':True}
 ds=UniversalArtifactDataset(banks,'val',cfg); a,b=ds[0]; c,d=ds[0]
 assert a.shape==b.shape==(19,512) and np.allclose(a,c) and np.allclose(b,d)
 print('PASS: zero-intrusive protocol tests')
if __name__=='__main__':main()
