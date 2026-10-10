from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'experiments' / 'kaya2018_zero_shot'
OUT0 = EXP / 'outputs' / 'zero_shot_epoch80'
TEMP = OUT0 / 'temporal_erd_raw_direct_sample'
OUT = OUT0 / 'mu_beta_mechanism_audit'
FS = 256
CH = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz']
IDX = {'C3': CH.index('C3'), 'C4': CH.index('C4')}
SIG = {'raw':'processed_input_v','direct':'direct_ola_centered_v','sample':'sample_ola_centered_v'}
BANDS = {'mu':(8.,12.), 'beta':(13.,30.)}


def wpsd(x):
    f,p = welch(x, fs=FS, nperseg=1024, noverlap=512, detrend='constant',
                scaling='density', average='median')
    m = (f>=1) & (f<=40)
    return f[m], p[m]


def bp(f,p,lo,hi):
    m=(f>=lo)&(f<=hi)
    return float(np.trapz(p[m], f[m]))


def corr(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y); x=x[m]; y=y[m]
    if len(x)<3 or np.std(x)<1e-12 or np.std(y)<1e-12:
        return np.nan,np.nan
    return float(spearmanr(x,y).statistic), float(pearsonr(x,y).statistic)


def load_subject(s):
    path = OUT0 / f'sub{s}_run0_epoch80_0_full.npz'
    z=np.load(path, allow_pickle=True)
    out={}
    for name,key in SIG.items():
        a=np.asarray(z[key], np.float64)
        if a.ndim!=2 or a.shape[0]!=19 or not np.all(np.isfinite(a)):
            raise RuntimeError(f'{name}: bad shape/data {a.shape}')
        out[name]=a
    if len({a.shape[1] for a in out.values()})!=1:
        raise RuntimeError(f'sub{s}: length mismatch')
    return out


def psd_residual_analysis(s, signals):
    rows=[]; curves=[]; peaks=[]
    sd=OUT/f'sub{s}'; sd.mkdir(parents=True,exist_ok=True)
    eps=1e-30
    for ch in ('C3','C4'):
        i=IDX[ch]; cache={}
        for name in ('raw','direct','sample'):
            f,p=wpsd(signals[name][i]); cache[name]=(f,p)
            mm=(f>=8)&(f<=12)
            peaks.append({'subject':s,'channel':ch,'signal':name,
                          'mu_peak_hz':float(f[mm][np.argmax(p[mm])])})
            for ff,pp in zip(f,p):
                curves.append({'subject':s,'channel':ch,'signal':name,
                               'frequency_hz':float(ff),'psd_v2_per_hz':float(pp)})
        rf,rp=cache['raw']
        # absolute PSD
        fig=plt.figure(figsize=(8,5),dpi=150)
        for name in ('raw','direct','sample'):
            f,p=cache[name]; plt.semilogy(f,p,label=name)
        plt.axvspan(8,12,alpha=.12,label='mu'); plt.axvspan(13,30,alpha=.08,label='beta')
        plt.xlim(1,40); plt.xlabel('Frequency (Hz)'); plt.ylabel('PSD (V^2/Hz)')
        plt.title(f'sub-{s} {ch}: RAW / DIRECT / SAMPLE PSD'); plt.legend(); plt.tight_layout()
        fig.savefig(sd/f'sub{s}_{ch}_psd.png',bbox_inches='tight'); plt.close(fig)

        for den in ('direct','sample'):
            df,dp=cache[den]
            res=signals['raw'][i]-signals[den][i]
            ef,ep=wpsd(res)
            for band,(lo,hi) in BANDS.items():
                r0=bp(rf,rp,lo,hi); d0=bp(df,dp,lo,hi); e0=bp(ef,ep,lo,hi)
                rows.append({'subject':s,'channel':ch,'comparison':f'raw_vs_{den}','band':band,
                             'raw_band_power':r0,'den_band_power':d0,
                             'den_over_raw_ratio':d0/r0,
                             'den_over_raw_db':10*np.log10(max(d0,eps)/max(r0,eps)),
                             'residual_band_power':e0,
                             'residual_over_raw_ratio':e0/r0,
                             'residual_over_raw_db':10*np.log10(max(e0,eps)/max(r0,eps))})
            gain=10*np.log10(np.maximum(dp,eps)/np.maximum(rp,eps))
            fig=plt.figure(figsize=(8,5),dpi=150)
            plt.plot(rf,gain,label=f'{den}/raw'); plt.axhline(0,ls=':')
            plt.axvspan(8,12,alpha=.12,label='mu'); plt.axvspan(13,30,alpha=.08,label='beta')
            plt.xlim(1,40); plt.xlabel('Frequency (Hz)'); plt.ylabel('PSD gain (dB)')
            plt.title(f'sub-{s} {ch}: {den.upper()} / RAW'); plt.legend(); plt.tight_layout()
            fig.savefig(sd/f'sub{s}_{ch}_{den}_psd_gain.png',bbox_inches='tight'); plt.close(fig)
            frac=10*np.log10(np.maximum(ep,eps)/np.maximum(rp,eps))
            fig=plt.figure(figsize=(8,5),dpi=150)
            plt.plot(rf,frac,label=f'raw-{den}'); plt.axhline(0,ls=':')
            plt.axvspan(8,12,alpha=.12,label='mu'); plt.axvspan(13,30,alpha=.08,label='beta')
            plt.xlim(1,40); plt.xlabel('Frequency (Hz)'); plt.ylabel('Residual/RAW PSD (dB)')
            plt.title(f'sub-{s} {ch}: residual spectrum'); plt.legend(); plt.tight_layout()
            fig.savefig(sd/f'sub{s}_{ch}_{den}_residual.png',bbox_inches='tight'); plt.close(fig)
    return pd.DataFrame(rows),pd.DataFrame(curves),pd.DataFrame(peaks)


def contrast_analysis(s):
    path=TEMP/f'sub{s}'/f'sub{s}_temporal_erd_curves.csv'
    if not path.exists():
        print(f'[WARN] skip MI-passive for sub{s}: missing {path}')
        return pd.DataFrame()
    df=pd.read_csv(path)
    out=[]
    for cond in ('left_hand','right_hand'):
      for band in ('mu','beta'):
       for ch in ('C3','C4'):
        raw=None
        for sig in ('raw','direct','sample'):
            mi=df[(df.signal==sig)&(df.condition==cond)&(df.band==band)&(df.channel==ch)][['time_s','median_erd_db']].rename(columns={'median_erd_db':'mi'})
            pa=df[(df.signal==sig)&(df.condition=='passive')&(df.band==band)&(df.channel==ch)][['time_s','median_erd_db']].rename(columns={'median_erd_db':'pa'})
            if mi.empty or pa.empty: continue
            q=mi.merge(pa,on='time_s',validate='one_to_one'); q=q[(q.time_s>=0)&(q.time_s<=3)].copy()
            q['contrast']=q.mi-q.pa
            if sig=='raw':
                raw=q[['time_s','contrast']].rename(columns={'contrast':'raw'})
            elif raw is not None:
                z=raw.merge(q[['time_s','contrast']].rename(columns={'contrast':'den'}),on='time_s',validate='one_to_one')
                rho,r=corr(z.raw,z.den); d=z.den-z.raw
                out.append({'subject':s,'comparison':f'raw_vs_{sig}','condition':cond,'band':band,'channel':ch,
                            'spearman_rho':rho,'pearson_r':r,
                            'mean_abs_diff_db':float(np.mean(np.abs(d))),
                            'mean_bias_db':float(np.mean(d)),
                            'raw_mean_contrast_db':float(z.raw.mean()),
                            'den_mean_contrast_db':float(z.den.mean())})
    return pd.DataFrame(out)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--subjects',nargs='+',type=int,default=[1,2,3,4,5,6,7]); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    bands=[]; curves=[]; peaks=[]; contrasts=[]
    for s in args.subjects:
        print('\n'+'='*88+f'\nSUBJECT {s}\n'+'='*88)
        sig=load_subject(s)
        b,c,p=psd_residual_analysis(s,sig)
        x=contrast_analysis(s)
        bands.append(b); curves.append(c); peaks.append(p)
        if not x.empty: contrasts.append(x)
        print(b[['subject','channel','comparison','band','den_over_raw_ratio','den_over_raw_db','residual_over_raw_ratio']].to_string(index=False))

    B=pd.concat(bands,ignore_index=True); C=pd.concat(curves,ignore_index=True); P=pd.concat(peaks,ignore_index=True)
    X=pd.concat(contrasts,ignore_index=True) if contrasts else pd.DataFrame()
    B.to_csv(OUT/'kaya_psd_attenuation_and_residual.csv',index=False)
    C.to_csv(OUT/'kaya_psd_curves.csv',index=False)
    P.to_csv(OUT/'kaya_mu_peak_frequency.csv',index=False)
    if not X.empty: X.to_csv(OUT/'kaya_mi_minus_passive_preservation.csv',index=False)

    print('\nCOHORT PSD SUMMARY')
    print(B.groupby(['comparison','band']).agg(
        den_over_raw_ratio_median=('den_over_raw_ratio','median'),
        den_over_raw_db_median=('den_over_raw_db','median'),
        residual_over_raw_ratio_median=('residual_over_raw_ratio','median')
    ).reset_index().to_string(index=False))
    if not X.empty:
        print('\nMI-PASSIVE CONTRAST SUMMARY')
        print(X.groupby(['comparison','band']).agg(
            spearman_median=('spearman_rho','median'),
            pearson_median=('pearson_r','median'),
            mad_db_median=('mean_abs_diff_db','median'),
            bias_db_median=('mean_bias_db','median')
        ).reset_index().to_string(index=False))
    print('\nMU PEAK SUMMARY')
    print(P.groupby(['signal','channel']).mu_peak_hz.agg(['median','min','max']).reset_index().to_string(index=False))
    print(f'\nSaved to: {OUT}')
    print('Server-safe: matplotlib Agg backend; no plt.show().')

if __name__=='__main__':
    main()
