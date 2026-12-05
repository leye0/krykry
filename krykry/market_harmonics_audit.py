"""Audit candidate price oscillations with dependence-preserving null and causal forecasts."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .market_harmonics import load, HALF, DAY
from .market_harmonics_residual import residualize

MARKETS=("spot","futures_um")
TARGET={"spot":{862},"futures_um":{3395,3095,5290}}
BLOCK=60
N_SIM=1999

def factor(assets,first):
    names=sorted(assets)
    x=np.stack([assets[s]["returns"] for s in names])
    r,_=residualize(x,first)
    scale=r[:,:HALF].std(axis=1)
    keep=scale>1e-12
    x,r=x[keep],r[keep]
    names=np.asarray(names)[keep].tolist()
    scale=scale[keep]
    z=r/scale[:,None]
    y=z.mean(axis=0)
    btc=z[names.index("BTCUSDT")]
    mask=np.array([s!="BTCUSDT" for s in names])
    # Fit BTC exposures on discovery only; no holdout refit.
    b=btc[:HALF]-btc[:HALF].mean()
    a=z[mask,:HALF]-z[mask,:HALF].mean(axis=1,keepdims=True)
    beta=(a@b)/max(b@b,1e-30)
    nonbtc=(z[mask]-beta[:,None]*btc).mean(axis=0)
    return y,nonbtc,btc,len(names)

def block_coeff(y,bins):
    f=np.array(bins)/HALF
    local=np.exp(-2j*np.pi*np.arange(BLOCK)[:,None]*f)
    blocks=y.reshape(-1,BLOCK)@local
    origin=np.exp(-2j*np.pi*np.arange(len(blocks))[:,None]*BLOCK*f)
    return blocks,origin

def phase_stat(blocks,origin):
    return np.abs((blocks*origin).sum(axis=0))/np.sqrt(np.maximum((abs(blocks)**2).sum(axis=0),1e-30))

def permutation_null(series,rng):
    # Same permutation for spot and futures, preserving simultaneous shocks,
    # within-block returns and cross-market dependence. Block exchangeability
    # is approximate; long-range dependence and time-of-day volatility may differ.
    bcount=HALF//BLOCK
    results=np.empty(N_SIM)
    for i in range(N_SIM):
        p=rng.permutation(bcount)
        results[i]=max(phase_stat(b[p],o).max() for b,o in series)
    return results

def daily(y,bins,start):
    t=np.arange(start,start+len(y))
    wave=np.exp(-2j*np.pi*t[:,None]*np.array(bins)/HALF)
    return (y[:,None]*wave).reshape(-1,DAY,len(bins)).sum(axis=1)

def fit_forecast(y,bins,window=120):
    # Predict return at t from returns at t-window ... t-1 only.
    t=np.arange(len(y))
    freq=np.array(bins)/HALF
    p=np.exp(2j*np.pi*t[:,None]*freq)
    v=y[:,None]*p.conj()
    sums=np.vstack([np.zeros((1,len(bins)),complex),np.cumsum(v,axis=0)])
    idx=np.arange(HALF,len(y))
    a=2*(sums[idx]-sums[idx-window])/window
    return (a*p[idx]).real.sum(axis=1)

def metrics(actual,pred,rng):
    error=actual-pred
    gain=actual**2-error**2
    g=gain.reshape(-1,DAY).sum(axis=1)
    v=(actual**2).reshape(-1,DAY).sum(axis=1)
    idx=rng.integers(0,len(g),(4000,len(g)))
    boot=g[idx].sum(axis=1)/np.maximum(v[idx].sum(axis=1),1e-30)
    return dict(r2_vs_zero=float(g.sum()/max(v.sum(),1e-30)),
        r2_day_bootstrap_95=[float(i) for i in np.quantile(boot,[.025,.975])],
        correlation=float(np.corrcoef(actual,pred)[0,1]),
        sign_accuracy=float(np.mean(np.sign(actual)==np.sign(pred))),
        observations=len(actual))

def run(source,previous,out):
    out.mkdir(parents=True,exist_ok=True)
    prior=json.loads(previous.read_text())["series"]
    groups,first=load(source)
    data={}
    for m in MARKETS:
        bins=[int(p["bin"]) for p in prior[m+"-returns"]["peaks"]]
        y,res,btc,n=factor(groups[m],first)
        blocks,origin=block_coeff(y[HALF:],bins)
        data[m]=(bins,y,res,btc,n,blocks,origin)
    rng=np.random.default_rng(20261205)
    null=permutation_null([(d[-2],d[-1]) for d in data.values()],rng)
    report={"method":"Equal-weight standardized returns; 40 discovery-selected frequencies; synchronous 60-minute block permutation, max-statistic over both markets; retrospective reuse of holdout; no fresh external validation.","permutations":N_SIM,"max_stat_null_95":float(np.quantile(null,.95)),"markets":{}}
    lines=["# Candidate oscillation audit","","Same 30-day sample; not a fresh holdout. All 40 discovery candidates enter the joint max-statistic. Block permutation is approximate.",""]
    for m,(bins,y,res,btc,n,blocks,origin) in data.items():
        a=daily(y[:HALF],bins,0); b=daily(y[HALF:],bins,HALF)
        rb=daily(res[HALF:],bins,HALF)
        bb=daily(btc[HALF:],bins,HALF)
        stat=phase_stat(blocks,origin)
        records=[]
        for i,k in enumerate(bins):
            d=b[:,i]; u=d/np.maximum(abs(d),1e-30)
            j=int(np.argmax(abs(d))); keep=np.arange(len(d))!=j
            record=dict(bin=k,period_min=HALF/k,previously_recurrent=k in TARGET[m],
                joint_max_p=float((1+np.sum(null>=stat[i]))/(N_SIM+1)),
                phase_stat=float(stat[i]),
                daily_phase_concentration=float(abs(u.mean())),
                discovery_daily_phase_concentration=float(abs((a[:,i]/np.maximum(abs(a[:,i]),1e-30)).mean())),
                daily_phase_without_largest=float(abs(u[keep].mean())),
                largest_day_energy_share=float(abs(d[j])**2/max(np.sum(abs(d)**2),1e-30)),
                btc_removed_coherent_power_ratio=float(abs(rb[:,i].sum())**2/max(abs(d.sum())**2,1e-30)),
                btc_daily_phase_concentration=float(abs((bb[:,i]/np.maximum(abs(bb[:,i]),1e-30)).mean())),
                daily_amplitude=abs(d).tolist(),daily_phase=np.angle(d).tolist())
            if k in TARGET[m]:
                record["causal_120min_forecast"]=metrics(y[HALF:],fit_forecast(y,[k]),rng)
            records.append(record)
        # First three discovery peaks (chosen without holdout); compare
        # retrospective surviving subset separately. No parameter tuning.
        forecast={}
        for label,ks in (("top3_discovery",bins[:3]),("previously_recurrent",sorted(TARGET[m]))):
            forecast[label]=metrics(y[HALF:],fit_forecast(y,ks),rng)
        forecast["last_return"]=metrics(y[HALF:],y[HALF-1:-1],rng)
        report["markets"][m]=dict(assets=n,candidates=records,forecast=forecast)
        lines += [f"## {m} — {n} assets","","| Period min | Joint p | Daily phase | Phase ex largest day | Largest day energy | Power after BTC removal | Forecast R² |","|---:|---:|---:|---:|---:|---:|---:|"]
        for r in records:
            if r["previously_recurrent"]:
                lines.append(f"| {r['period_min']:.3f} | {r['joint_max_p']:.4f} | {r['daily_phase_concentration']:.3f} | {r['daily_phase_without_largest']:.3f} | {r['largest_day_energy_share']:.1%} | {r['btc_removed_coherent_power_ratio']:.1%} | {r['causal_120min_forecast']['r2_vs_zero']:.4%} |")
        lines += ["",f"Candidates passing joint p<=0.05: {sum(r['joint_max_p']<=.05 for r in records)}.","","| Forecast | R² vs zero | Daily bootstrap interval | Sign accuracy |","|---|---:|---:|---:|"]
        for label,r in forecast.items():
            lo,hi=r["r2_day_bootstrap_95"]
            lines.append(f"| {label} | {r['r2_vs_zero']:.4%} | [{lo:.4%}, {hi:.4%}] | {r['sign_accuracy']:.2%} |")
        lines += [""]
        chosen=[i for i,k in enumerate(bins) if k in TARGET[m]]
        fig,ax=plt.subplots(figsize=(10,4))
        for i in chosen:
            ax.scatter(np.arange(15,30),np.angle(b[:,i]),label=f"{HALF/bins[i]:.2f} min")
        ax.set(xlabel="Day from Nov 4 UTC",ylabel="Phase (rad)",ylim=(-np.pi,np.pi),title=m+" / daily absolute phase")
        ax.legend();fig.tight_layout();fig.savefig(out/f"{m}-daily-phase.png",dpi=140);plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,4))
        for i in chosen:
            ax.plot(np.arange(15,30),abs(b[:,i]),marker="o",label=f"{HALF/bins[i]:.2f} min")
        ax.set(xlabel="Day from Nov 4 UTC",ylabel="Fourier amplitude",title=m+" / daily amplitude")
        ax.legend();fig.tight_layout();fig.savefig(out/f"{m}-daily-amplitude.png",dpi=140);plt.close(fig)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

def self_test():
    t=np.arange(HALF*2)
    k=3600
    y=np.cos(2*np.pi*t*k/HALF)
    pred=fit_forecast(y,[k])
    assert np.max(abs(y[HALF:]-pred))<1e-9
    changed=y.copy(); changed[HALF+5:]+=10
    assert np.allclose(fit_forecast(changed,[k])[:6],pred[:6])
    b,o=block_coeff(y[HALF:],[k])
    assert phase_stat(b,o)[0]>18
    d=daily(y[HALF:],[k],HALF)
    assert abs((d/abs(d)).mean())>.99

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("micro-data"))
    p.add_argument("--previous",type=Path,default=Path("harmonics-residual-results/report.json"))
    p.add_argument("--out",type=Path,default=Path("harmonics-audit-results"))
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.source,a.previous,a.out)
