"""Cross-asset spectral phase and minute lead/lag atlas, with frozen discovery links."""
import argparse
import json
import csv
from pathlib import Path
import numpy as np
from scipy import signal, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .market_harmonics import load, DAY, HALF

WIN=240
BANDS=((4,8),(8,16),(16,32))
N_LINKS=10

def panel(groups, market, neutral):
    names=sorted(groups[market])
    x=np.stack([groups[market][s]["returns"] for s in names])
    # Fixed discovery scale. Raw returns avoid injecting a noisy clock template.
    scale=x[:,:HALF].std(axis=1)
    valid=scale>1e-12
    names=np.asarray(names)[valid].tolist()
    x=x[valid]/scale[valid,None]
    btc=x[names.index("BTCUSDT")].copy()
    if neutral:
        b=btc[:HALF]-btc[:HALF].mean()
        a=x[:,:HALF]-x[:,:HALF].mean(axis=1,keepdims=True)
        beta=a@b/max(b@b,1e-30)
        x=x-beta[:,None]*btc
        keep=np.array([s!="BTCUSDT" for s in names])
        x=x[keep]; names=np.asarray(names)[keep].tolist()
        x=x/np.maximum(x[:,:HALF].std(axis=1,keepdims=True),1e-12)
    return names,x,btc

def daily_asym(x):
    out=[]
    for z in np.split(x,30,axis=1):
        z=z-z.mean(axis=1,keepdims=True)
        z=z/np.maximum(z.std(axis=1,keepdims=True),1e-12)
        c=z[:,:-1]@z[:,1:].T/(DAY-1)
        out.append(c-c.T) # positive row leads column
    return np.stack(out)

def spectral(x):
    n=len(x)
    f=np.fft.rfftfreq(WIN)
    mask=(f>=1/32)&(f<=1/4)
    f=f[mask]
    cross=np.zeros((2,len(f),n,n),complex)
    for day in range(30):
        z=x[:,day*DAY:(day+1)*DAY].reshape(n,-1,WIN)
        z=signal.detrend(z,axis=-1)
        z=np.fft.rfft(z*np.hanning(WIN),axis=-1)[...,mask]
        for k in range(len(f)):
            v=z[:,:,k]
            cross[day//15,k]+=v@v.conj().T
    lag=np.zeros((2,len(BANDS),n,n)); coherence=lag.copy()
    for h in range(2):
        c=cross[h]
        auto=np.maximum(c.diagonal(axis1=1,axis2=2).real,1e-30)
        coh=np.clip(abs(c)**2/(auto[:,:,None]*auto[:,None,:]),0,1)
        for k,(lo,hi) in enumerate(BANDS):
            s=(f>=1/hi)&(f<=1/lo)
            omega=2*np.pi*f[s,None,None]
            weight=coh[s]
            # For x_i leading x_j by d, X_i conj(X_j) has positive phase.
            # Fit slope through zero; valid as a local apparent delay, not causal.
            lag[h,k]=(weight*omega*np.angle(c[s])).sum(axis=0)/np.maximum((weight*omega**2).sum(axis=0),1e-30)
            coherence[h,k]=weight.mean(axis=0)
    return lag,coherence

def ranks(asym,lag,coh):
    # Frozen edge mask selected on discovery coherence, same mask in validation.
    mask=(coh[0,0]>=.3)&(coh[0,1]>=.3)
    np.fill_diagonal(mask,False)
    count=mask.sum(axis=1)
    eligible=count>=5
    lead=(lag[:,:2].mean(axis=1)*mask).sum(axis=-1)/np.maximum(count,1)
    a=(asym*mask).sum(axis=-1)/np.maximum(count,1)
    return lead,a,count,eligible,mask

def forecast(x,btc,i,j):
    # Current completed minute t predicts t+1. Compare same frozen
    # linear model with and without leader. Never use simultaneous target t+1.
    ix=np.arange(2, x.shape[1])
    columns=[np.ones(len(ix)),x[j,ix-1],x[j,ix-2],btc[ix-1],btc[ix-2]]
    base=np.stack(columns,axis=1)
    full=np.column_stack([base,x[i,ix-1],x[i,ix-2]])
    y=x[j,ix]; tr=ix<HALF; te=~tr
    p0=base[te]@np.linalg.lstsq(base[tr],y[tr],rcond=1e-10)[0]
    p1=full[te]@np.linalg.lstsq(full[tr],y[tr],rcond=1e-10)[0]
    y=y[te]
    e0=(y-p0)**2;e1=(y-p1)**2
    gain=(e0-e1).reshape(15,DAY).sum(axis=1)
    den=e0.reshape(15,DAY).sum(axis=1)
    return dict(incremental_r2=float(gain.sum()/max(den.sum(),1e-30)),
                positive_days=int((gain>0).sum()),
                baseline_sign_accuracy=float((np.sign(y)==np.sign(p0)).mean()),
                full_sign_accuracy=float((np.sign(y)==np.sign(p1)).mean()))

def compute(groups,market,neutral,out):
    names,x,btc=panel(groups,market,neutral)
    daily=daily_asym(x)
    asym=np.stack([daily[:15].mean(axis=0),daily[15:].mean(axis=0)])
    lag,coh=spectral(x)
    lead,alead,count,eligible,mask=ranks(asym,lag,coh)
    key=market+("_ex_btc" if neutral else "_raw")
    valid=np.flatnonzero(eligible)
    corr=float(stats.spearmanr(lead[0,valid],lead[1,valid]).statistic)
    order=valid[np.argsort(-lead[0,valid])]
    leaders=[dict(symbol=names[i], discovery_lag_sec=float(60*lead[0,i]),holdout_lag_sec=float(60*lead[1,i]),
                  holdout_rank=int(np.where(valid[np.argsort(-lead[1,valid])]==i)[0][0]+1),
                  discovery_asym=float(alead[0,i]),holdout_asym=float(alead[1,i]),neighbors=int(count[i])) for i in order]
    # A second, independent diagnostic at actual minute resolution. Select
    # at most 10 links per panel, by discovery lag asymmetry only among
    # coherent pairs with matching spectral lead sign. No holdout selection.
    ok=mask&(asym[0]>0)&(lag[0,:2].mean(axis=0)>0)
    candidates=np.argwhere(ok)
    candidates=sorted(candidates,key=lambda ij:asym[0,ij[0],ij[1]],reverse=True)[:N_LINKS]
    records=[]; samples=[]
    for i,j in candidates:
        rec=dict(leader=names[i],follower=names[j],discovery_asym=float(asym[0,i,j]),holdout_asym=float(asym[1,i,j]),
            discovery_lag_sec=float(60*lag[0,:2,i,j].mean()),holdout_lag_sec=float(60*lag[1,:2,i,j].mean()),
            discovery_coherence=float(coh[0,:2,i,j].mean()),holdout_coherence=float(coh[1,:2,i,j].mean()),
            positive_holdout_days=int((daily[15:,i,j]>0).sum()),forecast=forecast(x,btc,i,j))
        records.append(rec); samples.append(daily[15:,i,j])
    # Store full matrices with a plain CSV, labels and split.
    for h in range(2):
        for label,mat in (("minute-asymmetry",asym[h]),("spectral-delay-seconds",60*lag[h,:2].mean(axis=0)),("coherence",coh[h,:2].mean(axis=0))):
            with (out/f"{key}-half{h+1}-{label}.csv").open("w") as fp:
                w=csv.writer(fp);w.writerow(["row_leads_column"]+names)
                for name,row in zip(names,mat):w.writerow([name]+[f"{v:.8g}" for v in row])
    fig,axs=plt.subplots(1,2,figsize=(13,6),layout="constrained")
    order=np.argsort(-lead[0])
    lim=max(np.quantile(abs(lag[:,:2]),.98)*60,1)
    for h,ax in enumerate(axs):
        mat=60*lag[h,:2].mean(axis=0);mat=np.where(mask,mat,np.nan)
        im=ax.imshow(mat[np.ix_(order,order)],cmap="RdBu_r",vmin=-lim,vmax=lim,interpolation="nearest")
        ax.set(title=f"Half {h+1}",xlabel="Follower",ylabel="Leader")
        ticks=np.arange(0,len(names),5)
        ax.set_xticks(ticks,[names[order[i]].replace("USDT","") for i in ticks],rotation=90,fontsize=7)
        ax.set_yticks(ticks,[names[order[i]].replace("USDT","") for i in ticks],fontsize=7)
    fig.colorbar(im,ax=axs,label="Apparent lead in seconds (row before column)")
    fig.suptitle(key+" / fixed discovery ordering");fig.savefig(out/f"{key}-phase-matrix.png",dpi=150);plt.close(fig)
    return dict(assets=len(names),eligible_assets=len(valid),leader_rank_spearman=corr,leaders=leaders,links=records),samples

def joint_test(samples):
    # Approximate day-level symmetric null; common sign for all edges
    # preserves dependence across assets, markets and panels.
    x=np.asarray(samples).T
    denom=np.maximum(np.sqrt((x*x).sum(axis=0)),1e-30)
    obs=x.sum(axis=0)/denom
    signs=2*((np.arange(2**15,dtype=np.uint32)[:,None]>>np.arange(15,dtype=np.uint32))&1).astype(float)-1
    maxima=(signs@x/denom).max(axis=1)
    return [(float((maxima>=v-1e-12).mean()),float(v)) for v in obs]

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    groups,_=load(source)
    report={"method":"Raw and BTC-residual standardized returns; 240-minute Welch segments; cross-spectrum phase slope 4–16 min; discovery-coherence mask; 1-minute directed correlation difference; jointly corrected day sign-flip of discovery-selected links; frozen incremental next-minute forecast. Same historical month reused, not fresh external validation.","panels":{}}
    samples=[];links=[]
    for m in ("spot","futures_um"):
        for neutral in (False,True):
            key=m+("_ex_btc" if neutral else "_raw")
            r,s=compute(groups,m,neutral,out)
            report["panels"][key]=r
            samples+=s;links+=r["links"]
    for r,(p,stat) in zip(links,joint_test(samples)):
        r["joint_day_sign_p"]=p;r["holdout_stat"]=stat
    lines=["# Cross-asset lead/lag atlas","","Apparent delays below one minute are spectral estimates only. Joint day sign-flip p-values rely on approximate day independence and symmetry. Links selected on first half; same historical month as previous research.",""]
    for key,r in report["panels"].items():
        lines += [f"## {key} — {r['assets']} assets",f"Rank stability (Spearman): {r['leader_rank_spearman']:.3f}. Eligible: {r['eligible_assets']}.","",
                  "| Leader | Discovery lead s | Holdout lead s | Holdout rank |","|---|---:|---:|---:|"]
        for a in r["leaders"][:10]:
            lines.append(f"| {a['symbol']} | {a['discovery_lag_sec']:.2f} | {a['holdout_lag_sec']:.2f} | {a['holdout_rank']} |")
        lines += ["","| Leader → follower | Discovery asym | Holdout asym | Joint p | Incremental forecast R² | Positive days |","|---|---:|---:|---:|---:|---:|"]
        for a in r["links"]:
            lines.append(f"| {a['leader']} → {a['follower']} | {a['discovery_asym']:.4f} | {a['holdout_asym']:.4f} | {a['joint_day_sign_p']:.4f} | {a['forecast']['incremental_r2']:.4%} | {a['forecast']['positive_days']}/15 |")
        lines += [""]
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"summary.md").write_text("\n".join(lines));print("\n".join(lines))

def self_test():
    rng=np.random.default_rng(20)
    a=rng.normal(size=2*HALF); b=np.roll(a,1)
    x=np.stack([a,b])
    d=daily_asym(x)
    assert d[:,0,1].mean()>.9 and d[:,1,0].mean()<-.9
    lag,c=spectral(x)
    assert np.allclose(lag[:,:,0,1],1,atol=.05)
    assert np.allclose(lag[:,:,1,0],-1,atol=.05)
    f=forecast(x,np.zeros_like(a),0,1)
    assert f["incremental_r2"]>.99
    p,_=joint_test([np.ones(15)])[0]
    assert p<.001

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("micro-data"))
    p.add_argument("--out",type=Path,default=Path("harmonics-leadlag-results"))
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test()
    else:run(a.source,a.out)
