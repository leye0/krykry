"""Market dissonance: causal state features and incremental volatility forecasts."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import optimize, special, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .market_harmonics import load, DAY, HALF

FIT=10*DAY
STEP=15
WINDOWS=(60,240)
HORIZONS=(15,60)
EPS=1e-12

def entropy(p):
    p=np.maximum(p,0)
    p=p/max(p.sum(),EPS)
    return float(-np.sum(special.xlogy(p,p)))

def spectral_entropy(y):
    y=y-y.mean()
    p=abs(np.fft.rfft(y*np.hanning(len(y)))[1:])**2
    return entropy(p)/np.log(len(p)) if p.sum()>EPS else 0.

def structure(x):
    """State of a trailing window, not a centered or future window."""
    z=x-x.mean(axis=1,keepdims=True)
    s=np.sqrt((z*z).sum(axis=1))
    active=s>EPS
    z=z[active]/s[active,None]
    n=len(z)
    if n<2:return np.zeros(5)
    c=z@z.T
    eig=np.maximum(np.linalg.eigvalsh(c),0)
    p=eig/eig.sum()
    rank=np.exp(entropy(p))/min(n,x.shape[1]-1)
    mean_corr=(c.sum()-n)/(n*(n-1))
    # Equal weighted pairwise signed correlation, dominant-mode share,
    # effective correlation rank, dispersion of pairwise correlations,
    # normalized temporal spectral entropy of the common factor.
    return np.array([mean_corr,p[-1],rank,c[np.triu_indices(n,1)].std(),
                     spectral_entropy(x.mean(axis=0))])

def panel(assets):
    names=sorted(assets)
    raw=np.stack([assets[s]["returns"] for s in names])
    scale=raw[:,:FIT].std(axis=1)
    keep=scale>EPS
    x=raw[keep]/scale[keep,None]
    names=np.asarray(names)[keep].tolist()
    i=names.index("BTCUSDT");btc=x[i]
    b=btc[:FIT]-btc[:FIT].mean()
    a=x[:,:FIT]-x[:,:FIT].mean(axis=1,keepdims=True)
    beta=a@b/max(b@b,EPS)
    resid=(x-beta[:,None]*btc)[np.arange(len(x))!=i]
    resid/=np.maximum(resid[:,:FIT].std(axis=1,keepdims=True),EPS)
    vol=np.stack([assets[s]["volume"] for s in names]).mean(axis=0)
    return x,resid,btc,vol,names

def features(x,resid,btc,volume):
    n=x.shape[1]
    # t denotes first unseen minute; all feature slices end at t exclusive.
    times=np.arange(DAY,n-60+1,STEP)
    m=x.mean(axis=0);cross=(x*x).mean(axis=0)
    base=[];shape=[]
    for t in times:
        vals=[]
        for w in (15,60,240,DAY):
            for q in (m*m,cross,btc*btc):
                vals.append(np.log(q[t-w:t].mean()+EPS))
        for w in (60,240):
            vals.extend([volume[t-w:t].mean(),abs(m[t-w:t].mean())])
        for p in (DAY,480,60):
            angle=2*np.pi*t/p
            vals.extend([np.sin(angle),np.cos(angle)])
        base.append(vals)
        feat=[]
        for a in (x,resid):
            for w in WINDOWS:
                now=structure(a[:,t-w:t])
                prev=structure(a[:,t-2*w:t-w])
                feat.extend(now)
                feat.extend(now-prev)
        shape.append(feat)
    return times,np.asarray(base),np.asarray(shape),m*m,cross

def standardize(X,train):
    mu=X[train].mean(axis=0);sd=np.maximum(X[train].std(axis=0),EPS)
    return np.column_stack([np.ones(len(X)),(X-mu)/sd])

def ridge(X,y,alpha):
    pen=np.eye(X.shape[1])*alpha;pen[0,0]=0
    return np.linalg.solve(X.T@X+pen,X.T@y)

def logistic(X,y,alpha):
    def obj(b):
        z=X@b
        loss=np.logaddexp(0,z).sum()-y@z+.5*alpha*(b[1:]@b[1:])
        grad=X.T@(special.expit(z)-y);grad[1:]+=alpha*b[1:]
        return loss,grad
    r=optimize.minimize(obj,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",
                        options={"maxiter":500})
    if not r.success:raise RuntimeError(r.message)
    return r.x

def auc(y,p):
    n=y.sum();m=len(y)-n
    return float((stats.rankdata(p)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else None

def ap(y,p):
    if not y.sum():return None
    order=np.argsort(-p,kind="stable"); yy=y[order]
    # Score ties aggregated at last index of tie block.
    pp=p[order];ends=np.r_[np.flatnonzero(pp[:-1]!=pp[1:]),len(pp)-1]
    cum=np.cumsum(yy)[ends]
    return float(np.sum(np.diff(np.r_[0,cum])*cum/(ends+1))/y.sum())

def qloss(y,p):
    return y/np.maximum(p,EPS)+np.log(np.maximum(p,EPS))

def ci(gain,days):
    # Equal-weight nonoverlapping evaluation anchors. Resample whole days.
    unique=np.unique(days)
    chunks=np.array([gain[days==d].sum() for d in unique])
    counts=np.array([(days==d).sum() for d in unique])
    rng=np.random.default_rng(20261206)
    ix=rng.integers(0,len(unique),(4000,len(unique)))
    boot=chunks[ix].sum(axis=1)/counts[ix].sum(axis=1)
    return [float(v) for v in np.quantile(boot,[.025,.975])]

def evaluate(times,base,shape,variance,h):
    # Fit on first 10 days; next 5 for alpha and multiplicative calibration;
    # final 15 only score. Windows cannot straddle boundaries.
    y=np.array([variance[t:t+h].mean() for t in times])
    logy=np.log(y+EPS)
    train=times+h<=FIT
    cal=(times>=FIT)&(times+h<=HALF)
    test=(times>=HALF)&(times%h==0)
    event_threshold=float(np.quantile(y[train],.9))
    event=y>=event_threshold
    days=times[test]//DAY
    report={"n_test":int(test.sum()),"event_threshold":event_threshold,
            "event_rate":float(event[test].mean()),"models":{}}
    losses={};predictions={}
    for name,xx in (("baseline",base),("dissonance",np.column_stack([base,shape]))):
        X=standardize(xx,train)
        candidates=[]
        for alpha in (1.,10.,100.,1000.):
            b=ridge(X[train],logy[train],alpha)
            p=np.exp(np.clip(X@b,-30,20))
            k=float(y[cal].mean()/max(p[cal].mean(),EPS))
            # QLIKE-optimal scale on calibration set (mean of ratios).
            k=float(np.mean(y[cal]/np.maximum(p[cal],EPS)))
            p=np.maximum(p*k,EPS)
            candidates.append((float(qloss(y[cal],p[cal]).mean()),alpha,p))
        _,alpha,p=min(candidates,key=lambda v:v[0])
        cl=[]
        for a in (1.,10.,100.,1000.):
            b=logistic(X[train],event[train].astype(float),a)
            prob=special.expit(X@b)
            cl.append((float(np.mean((event[cal]-prob[cal])**2)),a,prob))
        _,ca,prob=min(cl,key=lambda v:v[0])
        yy=y[test];pp=p[test];ee=event[test];pr=prob[test]
        q=qloss(yy,pp);bs=(ee-pr)**2
        losses[name]=(q,bs)
        predictions[name]=(pp,pr)
        report["models"][name]=dict(qlike=float(q.mean()),brier=float(bs.mean()),
            auc=auc(ee,pr),average_precision=ap(ee,pr),
            log_variance_corr=float(np.corrcoef(np.log(yy+EPS),np.log(pp))[0,1]),
            ridge_alpha=alpha,logistic_alpha=ca)
    dq=losses["baseline"][0]-losses["dissonance"][0]
    db=losses["baseline"][1]-losses["dissonance"][1]
    report["incremental"]={"qlike_gain":float(dq.mean()),"qlike_gain_ci95":ci(dq,days),
        "brier_gain":float(db.mean()),"brier_gain_ci95":ci(db,days),
        "positive_qlike_days":int(sum(dq[days==d].mean()>0 for d in np.unique(days)))}
    return report,(times[test],y[test],predictions)

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    groups,_=load(source)
    report={"method":"Causal 15-min sampling; trailing 60/240-min correlation eigenspectra, effective rank, mean correlation, dispersion, spectral entropy and changes, raw and discovery-frozen BTC residual. Baseline past factor/panel/BTC volatility, volume, trend and clock. Fit 10 days; calibrate next 5; final 15 scored with nonoverlapping target windows. Same historical month; intervals descriptive, not multiple-test corrected. Primary outcomes: 60-min factor volatility QLIKE, both markets.","markets":{}}
    lines=["# Market dissonance atlas","","Positive incremental QLIKE or Brier gain means improvement over the volatility baseline. Day bootstrap intervals descriptive. Primary: 60-minute common-factor volatility; other rows exploratory.","",
           "| Market / target | Horizon | Baseline QLIKE | Dissonance QLIKE | Gain [95% interval] | AUC base / dissonance | Brier gain | Positive days |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for market in ("spot","futures_um"):
        x,r,btc,vol,names=panel(groups[market])
        t,b,s,factor,cross=features(x,r,btc,vol)
        mr={"assets":len(names),"experiments":{}}
        for label,var in (("factor",factor),("cross_section",cross)):
            for h in HORIZONS:
                res,plot=evaluate(t,b,s,var,h)
                mr["experiments"][f"{label}_{h}"]=res
                a=res["models"]["baseline"];d=res["models"]["dissonance"];g=res["incremental"];lo,hi=g["qlike_gain_ci95"]
                lines.append(f"| {market}/{label} | {h} | {a['qlike']:.4f} | {d['qlike']:.4f} | {g['qlike_gain']:.4f} [{lo:.4f}, {hi:.4f}] | {a['auc']:.3f} / {d['auc']:.3f} | {g['brier_gain']:.5f} | {g['positive_qlike_days']}/15 |")
                if label=="factor" and h==60:
                    tt,yy,pp=plot
                    fig,ax=plt.subplots(figsize=(12,4))
                    ax.semilogy(tt/DAY,yy+EPS,label="Observed",alpha=.55)
                    for k,(p,pr) in pp.items():ax.semilogy(tt/DAY,p,label=k,alpha=.8)
                    ax.set(xlabel="Days from Nov 4 UTC",ylabel="Future 60-min variance",title=market+" / frozen forecasts")
                    ax.legend();fig.tight_layout();fig.savefig(out/f"{market}-forecast.png",dpi=140);plt.close(fig)
        report["markets"][market]=mr
        fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
        # First window and raw panel: correlation, effective rank, temporal spectral entropy.
        for ax,i,name in zip(axes,(0,2,4),("Mean correlation","Normalized effective rank","Spectral entropy")):
            ax.plot(t/DAY,s[:,i],lw=.7);ax.axvline(15,color="gray",ls=":");ax.set_ylabel(name)
        axes[-1].set_xlabel("Days from Nov 4 UTC")
        fig.suptitle(market+" / trailing 60-minute dissonance state")
        fig.tight_layout();fig.savefig(out/f"{market}-state.png",dpi=140);plt.close(fig)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"summary.md").write_text("\n".join(lines));print("\n".join(lines))

def self_test():
    rng=np.random.default_rng(3)
    a=rng.normal(size=240)
    s=structure(np.stack([a]*8))
    assert s[0]>.999 and s[1]>.999 and s[2]<.13
    b=structure(rng.normal(size=(8,240)))
    assert b[2]>.9 and b[0]<.2
    assert spectral_entropy(np.cos(np.arange(240)*2*np.pi/12))<spectral_entropy(a)
    assert auc(np.array([False,False,True,True]),np.arange(4))==1
    assert abs(ap(np.array([False,False,True,True]),np.arange(4))-1)<1e-12
    x=np.column_stack([np.ones(100),rng.normal(size=100)])
    y=x[:,1]>0
    assert auc(y,special.expit(x@logistic(x,y.astype(float),1)))==1
    assert np.allclose(ci(np.ones(30),np.repeat(np.arange(15),2)),[1,1])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("micro-data"))
    p.add_argument("--out",type=Path,default=Path("harmonics-dissonance-results"))
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test()
    else:run(a.source,a.out)
