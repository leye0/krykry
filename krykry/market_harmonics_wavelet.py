"""Time-frequency exploration of correlated crypto returns with joint surrogate tests."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import fft, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .market_harmonics import load, HALF, DAY
from .market_harmonics_audit import factor

PERIODS=4*2**(np.arange(25)/4)
LABELS=("spot","perpetual","spot_ex_btc","perpetual_ex_btc")
N_SIM=199
OMEGA=6.0

class Bank:
    def __init__(self,n,periods=PERIODS):
        self.n=n
        self.periods=np.asarray(periods)
        scales=OMEGA*self.periods/(2*np.pi)
        self.edges=np.ceil(5*scales+1.5*self.periods).astype(int)
        self.nfft=fft.next_fast_len(n+2*int(self.edges.max()))
        f=2*np.pi*fft.fftfreq(self.nfft)
        # Analytic Morlet-like frequency response, corrected to zero DC.
        a=scales[:,None]*f[None,:]
        h=np.exp(-.5*(a-OMEGA)**2)-np.exp(-.5*OMEGA**2)*np.exp(-.5*a*a)
        h[:,f<0]=0
        h/=np.sqrt(np.mean(h*h,axis=1,keepdims=True))
        self.h=h.astype(np.float32)
        self.demod=np.exp(-2j*np.pi*np.arange(n)[None,:]/self.periods[:,None]).astype(np.complex64)

    def transform(self,x):
        X=fft.fft(np.asarray(x,dtype=np.float32),n=self.nfft,axis=-1)
        return fft.ifft(X[:,None,:]*self.h[None,:,:],axis=-1)[...,:self.n]

    def score(self,x,w=None):
        if w is None: w=self.transform(x)
        z=w*self.demod
        power=np.empty(z.shape,dtype=np.float32)
        for i,p in enumerate(self.periods):
            width=int(round(3*p))
            # Require phase persistence over roughly three cycles.
            coherent=ndimage.uniform_filter1d(z[:,i],width,axis=-1)
            variance=ndimage.uniform_filter1d(np.asarray(x*x,dtype=np.float32),width,axis=-1)
            power[:,i]=abs(coherent)**2/np.maximum(variance,1e-12)
            e=self.edges[i]
            power[:,i,:e]=np.nan
            power[:,i,-e:]=np.nan
        return power

def joint_null(x,bank,rng,block):
    # Common random signs preserve the complete instantaneous cross-series
    # product matrix and volatility path; block signs also preserve most
    # within-block serial dependence. Neither is a universal market null.
    n=x.shape[-1]
    result=np.empty(N_SIM)
    for i in range(N_SIM):
        offset=int(rng.integers(block))
        s=np.repeat(rng.choice([-1,1],size=(n+offset+block-1)//block),block)[offset:offset+n]
        result[i]=np.nanmax(bank.score(x*s))
    return result

def episodes(scores,w,bank,thresholds,nulls,first,half_index):
    records=[]
    cutoff=max(thresholds)
    for m,label in enumerate(LABELS):
        # Search connected significant time intervals along the strongest
        # scale ridge. This is descriptive; the null is corrected over all
        # time points, scales and four series within a half.
        z=np.nan_to_num(scores[m],nan=-1)
        ridge=z.argmax(axis=0)
        best=z.max(axis=0)
        mask=best>cutoff
        changes=np.diff(np.r_[False,mask,False].astype(int))
        for start,end in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
            j=start+int(np.argmax(best[start:end]))
            k=int(ridge[j])
            p=bank.periods[k]
            # Count only intervals lasting at least one estimated cycle.
            if end-start<p: continue
            peak=float(best[j])
            records.append(dict(series=label,start_min=int(start+half_index*HALF),end_min_exclusive=int(end+half_index*HALF),
                start_ms=int(first+(start+half_index*HALF)*60000),peak_min=int(j+half_index*HALF),peak_period_min=float(p),
                period_start_min=float(bank.periods[ridge[start]]),period_end_min=float(bank.periods[ridge[end-1]]),
                duration_cycles=float((end-start)/p),score=peak,
                p_joint_sign=float((1+np.sum(nulls[0]>=peak))/(N_SIM+1)),
                p_joint_block5=float((1+np.sum(nulls[1]>=peak))/(N_SIM+1))))
    return sorted(records,key=lambda d:d["score"],reverse=True)

def smooth_cross(a,b,p):
    width=int(round(3*p))
    ab=ndimage.uniform_filter1d(a*b.conj(),width)
    aa=ndimage.uniform_filter1d(abs(a)**2,width)
    bb=ndimage.uniform_filter1d(abs(b)**2,width)
    return np.clip(abs(ab)**2/np.maximum(aa*bb,1e-20),0,1),np.angle(ab)

def relations(w,bank,scores):
    result=[]
    for left,right in ((0,1),(2,3)):
        for k,p in enumerate(bank.periods):
            e=bank.edges[k]
            coh,phase=smooth_cross(w[left,k],w[right,k],p)
            valid=np.isfinite(scores[left,k])&np.isfinite(scores[right,k])
            # High-power subset fixed as top 10% of the weaker local score.
            strength=np.minimum(scores[left,k],scores[right,k])
            selected=valid&(strength>=np.quantile(strength[valid],.9))
            u=np.exp(1j*phase[selected])
            result.append(dict(pair=LABELS[left]+"/"+LABELS[right],period_min=float(p),
                median_coherence=float(np.median(coh[valid])),
                high_power_median_coherence=float(np.median(coh[selected])),
                high_power_phase_concentration=float(abs(u.mean())),
                high_power_phase_lag_minutes=float(np.angle(u.mean())*p/(2*np.pi))))
    # Phase locking of octave pairs within the same factor. Descriptive only:
    # wavelet overlap and nonsinusoidal shocks can create apparent coupling.
    octave=[]
    for m,label in enumerate(LABELS):
        for k in range(4,len(bank.periods)):
            p=bank.periods[k]
            v=np.exp(1j*(np.angle(w[m,k-4])-2*np.angle(w[m,k])))
            local=abs(ndimage.uniform_filter1d(v,int(round(6*p))))
            valid=np.isfinite(scores[m,k])&np.isfinite(scores[m,k-4])
            strength=np.minimum(scores[m,k],scores[m,k-4])
            sel=valid&(strength>=np.quantile(strength[valid],.9))
            octave.append(dict(series=label,fundamental_min=float(p),harmonic_min=float(p/2),
                median_lock=float(np.median(local[valid])),high_power_median_lock=float(np.median(local[sel]))))
    return result,octave

def plot(out,half,scores,thresholds,bank):
    fig,axes=plt.subplots(4,1,figsize=(13,10),sharex=True)
    for i,ax in enumerate(axes):
        z=scores[i,:,::4]
        img=ax.pcolormesh((np.arange(0,bank.n,4)+half*HALF)/DAY,bank.periods,
            np.log2(np.maximum(z,1e-4)),shading="auto",cmap="magma",vmin=-4,vmax=np.log2(max(thresholds))+1)
        ax.set(yscale="log",ylabel="Period min",title=LABELS[i])
    axes[-1].set_xlabel("Days from Nov 4 UTC")
    fig.colorbar(img,ax=axes,label="log2 local coherent score")
    fig.savefig(out/f"half-{half+1}-scalogram.png",dpi=140,bbox_inches="tight");plt.close(fig)

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    groups,first=load(source)
    spot,sres,_,_=factor(groups["spot"],first)
    perp,pres,_,_=factor(groups["futures_um"],first)
    x=np.stack([spot,perp,sres,pres])
    rng=np.random.default_rng(20261206)
    bank=Bank(HALF)
    report={"method":"Complex Morlet bank 4–256 min; locally demodulated power normalized by local variance; joint max across scales,time,four factors; two common sign nulls (1 and 5 minute blocks); same month reused, not external validation; centered wavelets are retrospective, not forecasts.","surrogates_per_null":N_SIM,"halves":[]}
    lines=["# Time-frequency atlas","","Same November–December panel. Two dependence-preserving sign nulls; 95th percentile of maximum score across four factors, all times and scales per half. Episodes must exceed both thresholds for at least one cycle. Cross-wavelet lag and octave locking are descriptive only.",""]
    for half in range(2):
        y=x[:,half*HALF:(half+1)*HALF]
        w=bank.transform(y)
        s=bank.score(y,w)
        nulls=[joint_null(y,bank,rng,b) for b in (1,5)]
        thresholds=[float(np.quantile(a,.95,method="higher")) for a in nulls]
        eps=episodes(s,w,bank,thresholds,nulls,first,half)
        rel,octave=relations(w,bank,s)
        maxima={l:float(np.nanmax(s[i])) for i,l in enumerate(LABELS)}
        report["halves"].append(dict(half=half+1,thresholds=thresholds,maxima=maxima,episodes=eps,coherence=rel,octaves=octave))
        lines += [f"## Half {half+1}","",f"Joint null thresholds: {thresholds[0]:.3f} (1 min), {thresholds[1]:.3f} (5 min).","",
            "| Series | Max score | Significant episodes |","|---|---:|---:|"]
        for l in LABELS:
            lines.append(f"| {l} | {maxima[l]:.3f} | {sum(e['series']==l for e in eps)} |")
        lines += ["","| Series | Peak period min | Start day | Duration cycles | Joint p (1/5 min) |","|---|---:|---:|---:|---:|"]
        for e in eps[:15]:
            lines.append(f"| {e['series']} | {e['peak_period_min']:.2f} | {e['start_min']/DAY:.3f} | {e['duration_cycles']:.2f} | {e['p_joint_sign']:.3f}/{e['p_joint_block5']:.3f} |")
        lines += ["","Selected cross-market coherence (descriptive):","","| Pair | Period min | Median coherence | High-power lag min |","|---|---:|---:|---:|"]
        for r in rel:
            if r["period_min"] in (4,8,16,32,64,128,256):
                lines.append(f"| {r['pair']} | {r['period_min']:.0f} | {r['median_coherence']:.3f} | {r['high_power_phase_lag_minutes']:.3f} |")
        lines += [""]
        plot(out,half,s,thresholds,bank)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

def self_test():
    n=4096;t=np.arange(n);bank=Bank(n,np.array([8.,16.,32.,64.]))
    y=np.cos(2*np.pi*t/16)
    w=bank.transform(np.stack([y,np.cos(2*np.pi*(t-2)/16)]))
    s=bank.score(np.stack([y,np.cos(2*np.pi*(t-2)/16)]),w)
    assert np.nanargmax(np.nanmean(s[0],axis=-1))==1
    c,p=smooth_cross(w[0,1],w[1,1],16)
    assert np.median(c[500:-500])>.99
    assert abs(np.median(p[500:-500])-np.pi/4)<.01
    assert np.isnan(s[0,1,0]) and np.isnan(s[0,1,-1])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("micro-data"))
    p.add_argument("--out",type=Path,default=Path("harmonics-wavelet-results"))
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.source,a.out)
