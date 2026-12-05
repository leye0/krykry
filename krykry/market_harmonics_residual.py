"""Remove UTC clock seasonality; search residual spectra on untouched holdout."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .market_harmonics import load, DAY, HALF, spectrum

def residualize(x, first_ms):
    # UTC offset accounts for snapshots not starting at midnight.
    offset = (first_ms // 60000) % DAY
    d = x.reshape(len(x), 30, DAY)
    train = d[:, :15]
    # Each discovery day is detrended with a template that excludes itself.
    # Holdout uses the frozen training template only.
    template = np.median(train, axis=1)
    r = np.empty_like(d)
    for i in range(15):
        r[:,i] = train[:,i] - np.median(np.delete(train,i,axis=1),axis=1)
    r[:,15:] = d[:,15:] - template[:,None,:]
    return r.reshape(x.shape), np.roll(template,offset,axis=1)

def power(x):
    f,p,g = spectrum(x)
    return f,p,g

def contrasts(p, clock):
    # Do not let strong calendar lines inflate the local background.
    a = p.copy()
    valid = ~clock
    a[clock] = np.interp(np.flatnonzero(clock),np.flatnonzero(valid),a[valid])
    return p / np.maximum(ndimage.median_filter(a,size=41,mode="nearest"),1e-30)

def examine(x, names, first, out, key):
    residual, template = residualize(x,first)
    # A single identical universe for all four spectra.
    good = np.ones(len(x),dtype=bool)
    for z in (x[:,:HALF],x[:,HALF:],residual[:,:HALF],residual[:,HALF:]):
        good &= signal.detrend(z,axis=1).std(axis=1)>1e-12
    x,residual,template = x[good],residual[good],template[good]
    names=np.asarray(names)[good].tolist()
    fa,pa,_=power(residual[:,:HALF]); fb,pb,_=power(residual[:,HALF:])
    _,rawa,_=power(x[:,:HALF]); _,rawb,_=power(x[:,HALF:])
    a,b=pa.mean(axis=0),pb.mean(axis=0)
    oa,ob=rawa.mean(axis=0),rawb.mean(axis=0)
    k=np.arange(len(a))
    periods=np.divide(HALF,k,out=np.full(len(k),np.inf),where=k>0)
    # A 15-day FFT contains exact daily harmonics at multiples of 15.
    # Exclude +/-2 bins to protect against Hann leakage and timing jitter.
    clock=np.minimum(k%15,15-k%15)<=2
    allowed=(periods>=3)&(periods<=3*DAY)&~clock
    ca,cb=contrasts(a,clock),contrasts(b,clock)
    peaks=signal.find_peaks(ca)[0]
    peaks=sorted(peaks[allowed[peaks]],key=lambda i:ca[i],reverse=True)[:20]
    def unit(z):
        return z/np.maximum(abs(z),1e-30)
    ua,ub=unit(fa),unit(fb)
    # Independent-phase benchmark is descriptive, not a p-value:
    # shared market shocks invalidate independence across assets.
    rows=[]
    for i in peaks:
        near=[j for j in range(i-1,i+2) if allowed[j]]
        j=max(near,key=lambda j:cb[j])
        # Phase agreement after frequency translation to a common global origin.
        # Identical half-length makes FFT-bin phase advance exactly 2*pi*i.
        rows.append(dict(period_min=float(periods[i]),holdout_period_min=float(periods[j]),
                         bin=int(i),discovery=float(ca[i]),holdout=float(cb[j]),
                         phase_a=float(abs(ua[:,i].mean())),phase_b=float(abs(ub[:,i].mean())),
                         phase_repeat=float(abs((ua[:,i].conj()*ub[:,i]).mean())),
                         global_phase_shift=float(np.angle((ua[:,i].conj()*ub[:,i]).mean())),
                         holdout_rank_percentile=float((cb[allowed]<=cb[j]).mean())))
    recurrent=[r for r in rows if r["discovery"]>=3 and r["holdout"]>=3]
    harmonic=[]
    for lo in recurrent:
        for hi in recurrent:
            n=round(hi["bin"]/lo["bin"])
            if 2<=n<=12 and abs(hi["bin"]-n*lo["bin"])<=1:
                harmonic.append(dict(fundamental_min=lo["period_min"],harmonic_min=hi["period_min"],multiple=n))
    # Absolute spectral power of standardized-by-training-scale series.
    # Unlike normalized fractions, this measures actual attenuation.
    scale=signal.detrend(x[:,:HALF],axis=1).std(axis=1)
    w=np.hanning(HALF)
    def absolute(z):
        return (abs(np.fft.rfft(signal.detrend(z,axis=1)/scale[:,None]*w,axis=1))**2).mean(axis=0)
    old,new=absolute(x[:,HALF:]),absolute(residual[:,HALF:])
    clock_rows=[]
    for p in (1440,720,480,360,60,30,20,15,12,10,7.5,6,5,3.75,3):
        i=round(HALF/p)
        clock_rows.append(dict(period_min=p,raw_power=float(old[i]),residual_power=float(new[i]),
                              retained_fraction=float(new[i]/max(old[i],1e-30))))
    plot=(periods>=3)&(periods<=3*DAY)
    fig,ax=plt.subplots(figsize=(11,5))
    ax.loglog(periods[plot],old[plot],label="Raw holdout",alpha=.65)
    ax.loglog(periods[plot],new[plot],label="Clock removed / holdout",alpha=.8)
    ax.set(xlabel="Period (minutes)",ylabel="Power (fixed training scale)",title=key+" / calendar removal")
    ax.legend();fig.tight_layout();fig.savefig(out/f"{key}-clock-removal.png",dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    ax.semilogx(periods[allowed],ca[allowed],label="Discovery")
    ax.semilogx(periods[allowed],cb[allowed],label="Holdout",alpha=.7)
    ax.axhline(3,color="gray",linestyle=":")
    ax.set(xlabel="Period (minutes)",ylabel="Local spectral contrast",title=key+" / non-clock frequencies")
    ax.legend();fig.tight_layout();fig.savefig(out/f"{key}-residual.png",dpi=130);plt.close(fig)
    return dict(assets=len(names),symbols=names,clock=clock_rows,peaks=rows,recurrent=recurrent,harmonics=harmonic,
                clock_excluded_fraction=float(clock[plot].mean()))

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    groups,first=load(source)
    report={"method":"Per-asset minute-of-day median; leave-one-day-out discovery, frozen 15-day training template for holdout; daily harmonic +/-2 bins excluded; exploratory recurrence threshold 3, not corrected significance.","series":{}}
    for market,assets in groups.items():
        names=sorted(assets)
        if not names: continue
        for field in assets[names[0]]:
            if field=="logprice": continue
            key=market+"-"+field
            report["series"][key]=examine(np.stack([assets[s][field] for s in names]),names,first,out,key)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    lines=["# Clock-residual spectral atlas","","UTC minute-of-day template trained on first 15 days. Non-clock peaks must recur in the second half; threshold 3 is descriptive, not a p-value.",""]
    for key,v in report["series"].items():
        lines += [f"## {key} — {v['assets']} assets", "",
                  "| Clock period min | Holdout power retained |","|---:|---:|"]
        for r in v["clock"]:
            if r["period_min"] in (720,480,360,60,30,15,5):
                lines.append(f"| {r['period_min']} | {100*r['retained_fraction']:.2f}% |")
        lines += ["","| Residual period min | Discovery contrast | Holdout contrast | Phase A/B | Repeat |","|---:|---:|---:|---:|---:|"]
        for r in v["recurrent"]:
            lines.append(f"| {r['period_min']:.3f} | {r['discovery']:.2f} | {r['holdout']:.2f} | {r['phase_a']:.2f}/{r['phase_b']:.2f} | {r['phase_repeat']:.2f} |")
        lines += ["",f"Recurrent non-clock peaks: {len(v['recurrent'])}; harmonic candidates: {len(v['harmonics'])}.",""]
    (out/"summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

def self_test():
    t=np.arange(2*HALF)
    x=np.stack([3*np.sin(2*np.pi*t/15)+np.sin(2*np.pi*t/17) for _ in range(3)])
    r,_=residualize(x,0)
    f=np.abs(np.fft.rfft(r[0,HALF:]))
    raw=np.abs(np.fft.rfft(x[0,HALF:]))
    assert f[HALF//15] < .05*raw[HALF//15]
    i=round(HALF/17)
    assert f[i] > .8*raw[i]

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=Path("micro-data"))
    parser.add_argument("--out",type=Path,default=Path("harmonics-residual-results"))
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: self_test()
    else: run(args.source,args.out)
