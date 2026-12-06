"""Collective leading index vs BTC and realistic bar-level execution proxies."""
import argparse
import json
from pathlib import Path
import numpy as np
from .market_harmonics import load, DAY, HALF

HORIZONS=(1,3,5)
DELAYS=(0,1)
COSTS=(0,5,10,20,40)
QUANTILES=(0,.8,.95)
TARGETS={"spot":("NEOUSDT","LDOUSDT","OPUSDT","WIFUSDT"),
         "futures_um":("BANDUSDT","SUSHIUSDT","NEOUSDT","ROSEUSDT")}
FIT_END=10*DAY

def fit(x,y):
    return np.linalg.lstsq(x,y,rcond=1e-10)[0]

def timeline(n,delay,h):
    t=np.arange(2,n-delay-h-1)
    entry=t+1+delay
    return t,entry,entry+h

def trade(t,pred,ret,threshold,h,short_allowed,volume,entry):
    # Signals come from completed bars; next-open execution is a proxy.
    # No forward-volume or forward-return filter is allowed.
    position=np.where(pred>threshold,1,np.where((pred<-threshold)&short_allowed,-1,0))
    picks=[]; next_signal=-1
    for i in np.flatnonzero(position):
        if t[i]>=next_signal:
            picks.append(i);next_signal=t[i]+h
    i=np.array(picks,dtype=int)
    pnl=position[i]*ret[i]*10000
    days=t[i]//DAY-15
    out={"trades":len(i),"longs":int((position[i]>0).sum()),"shorts":int((position[i]<0).sum()),
         "gross_bps_per_trade":float(pnl.mean()) if len(i) else None,
         "entry_zero_volume_fraction":float((volume[entry[i]]<=0).mean()) if len(i) else None,
         "costs":{}}
    rng=np.random.default_rng(20261206)
    idx=rng.integers(0,15,(2000,15))
    for c in COSTS:
        net=pnl-c
        daily=np.bincount(days,weights=net,minlength=15)
        daily_n=np.bincount(days,minlength=15)
        boot=daily[idx].sum(axis=1)/np.maximum(daily_n[idx].sum(axis=1),1)
        out["costs"][str(c)]={"net_bps_per_trade":float(net.mean()) if len(i) else None,
             "net_bps_sum":float(net.sum()),"positive_days":int((daily>0).sum()),
             "daily_bootstrap_95_bps_per_trade":[float(v) for v in np.quantile(boot,[.025,.975])] if len(i) else None}
    return out

def evaluate(groups,source,market,target):
    assets=groups[market]
    names=sorted(assets)
    raw=np.stack([assets[s]["returns"] for s in names])
    scale=raw[:,:FIT_END].std(axis=1)
    keep=scale>1e-12
    z=raw[keep]/scale[keep,None]
    names=np.asarray(names)[keep].tolist()
    j=names.index(target);b=names.index("BTCUSDT")
    others=np.array([i for i in range(len(names)) if i not in (j,b)])
    with np.load(source/f"{market}-{target}.npz",allow_pickle=False) as f:
        bars=f["values"]
    op=bars[:,0];volume=bars[:,5]
    if not np.isfinite(op).all() or (op<=0).any():raise ValueError("invalid open "+target)
    # Discovery-only conditional correlation of leader returns with target's next
    # close return, after controlling for BTC and target's own two lagged returns.
    s=np.arange(2,FIT_END-1)
    base=np.column_stack([np.ones(len(s)),z[j,s],z[j,s-1],z[b,s],z[b,s-1]])
    label=z[j,s+1]
    e=label-base@fit(base,label)
    x=z[others][:,s].T
    xr=x-base@fit(base,x)
    score=xr.T@e/np.maximum(np.sqrt((xr*xr).sum(axis=0)*(e@e)),1e-30)
    order=others[np.argsort(-score)]
    leaders=order[:8]
    broad=z[others].mean(axis=0)
    collective=z[leaders].mean(axis=0)
    # Fixed weights from first 10 days, never re-fit on validation or holdout.
    out={"leaders":[names[i] for i in leaders],
         "median_quote_volume_per_minute":float(np.median(volume)),
         "zero_close_return_fraction":float((raw[keep][j,HALF:]==0).mean()),
         "zero_volume_fraction":float((volume[HALF:]==0).mean()),"experiments":[]}
    for delay in DELAYS:
        for h in HORIZONS:
            t,en,ex=timeline(len(op),delay,h)
            y=op[ex]/op[en]-1
            tr=ex<FIT_END;cal=(t>=FIT_END)&(ex<HALF);te=t>=HALF
            X0=np.column_stack([np.ones(len(t)),z[j,t],z[j,t-1],z[b,t],z[b,t-1]])
            X1=np.column_stack([X0,broad[t],broad[t-1]])
            X2=np.column_stack([X0,collective[t],collective[t-1]])
            X3=np.column_stack([X0,broad[t],broad[t-1],collective[t],collective[t-1]])
            rec={"delay_min":delay,"horizon_min":h,"models":{}}
            baseline=None
            for name,X in (("btc_baseline",X0),("broad",X1),("leaders8",X2),("combined",X3)):
                p=X@fit(X[tr],y[tr])
                err=float(np.sum((y[te]-p[te])**2))
                if baseline is None:baseline=err
                row={"r2_vs_btc_baseline":float(1-err/max(baseline,1e-30)),
                    "r2_vs_zero":float(1-err/max(float(y[te]@y[te]),1e-30)),
                    "sign_accuracy":float((np.sign(y[te])==np.sign(p[te])).mean()),
                    "thresholds":{}}
                for q in QUANTILES:
                    threshold=float(np.quantile(abs(p[cal]),q)) if q else 0.
                    row["thresholds"][str(q)]={"threshold_bps":threshold*10000,
                         **trade(t[te],p[te],y[te],threshold,h,market!="spot",volume,en[te])}
                rec["models"][name]=row
            out["experiments"].append(rec)
    return out

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    groups,_=load(source)
    report={"method":"Same 30-day historical panel, retrospectively nominated targets. First 10 days fit and select leaders, next 5 calibrate magnitude thresholds, final 15 score frozen models. Signal at minute close; entry next bar open or one bar later, exit open after 1/3/5 min. Spot long only; futures long/short. Non-overlapping fixed-notional trades; hypothetical round-trip all-in cost grid, no order book, funding or market impact. PnL sum is not compounded account return. Daily bootstrap descriptive, not multiple-test corrected.","targets":{}}
    lines=["# Collective market precursor experiment","","Retrospective targets; same month as earlier work. Zero delay next-open is optimistic. One-minute additional delay is the primary execution stress. Costs are hypothetical round-trip bps, not actual venue quotes.","",
      "| Market / target | Model | Delay / hold min | Incremental R² | Trades | Gross bps/trade | Net at 10 bps | Positive days at 10 bps |","|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return "n/a" if x is None else f"{x:.3f}"
    for market,targets in TARGETS.items():
        for target in targets:
            if target not in groups[market]:continue
            r=evaluate(groups,source,market,target)
            key=market+"/"+target;report["targets"][key]=r
            # Compact fixed primary comparison; every scenario is in JSON.
            for rec in r["experiments"]:
                if rec["horizon_min"]!=1:continue
                for m in ("btc_baseline","combined"):
                    v=rec["models"][m];q=v["thresholds"]["0.95"];cost=q["costs"]["10"]
                    lines.append(f"| {key} | {m} | {rec['delay_min']}/1 | {v['r2_vs_btc_baseline']:.3%} | {q['trades']} | {fmt(q['gross_bps_per_trade'])} | {fmt(cost['net_bps_per_trade'])} | {cost['positive_days']}/15 |")
    lines += ["","## Selected index constituents and liquidity diagnostics","","| Target | Leaders (first 10 days) | Median quote volume/min | Zero returns (holdout) | Zero volume (holdout) |","|---|---|---:|---:|---:|"]
    for k,r in report["targets"].items():
        lines.append(f"| {k} | {', '.join(r['leaders'])} | {r['median_quote_volume_per_minute']:.0f} | {r['zero_close_return_fraction']:.2%} | {r['zero_volume_fraction']:.2%} |")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"summary.md").write_text("\n".join(lines));print("\n".join(lines))

def self_test():
    t,en,ex=timeline(100,1,3)
    assert np.all(en==t+2) and np.all(ex==en+3) and ex[-1]==99
    t=np.arange(HALF,HALF+10)
    r=trade(t,np.ones(10),np.full(10,.002),0,3,False,np.ones(2*HALF),t+1)
    assert r["trades"]==4 and r["costs"]["10"]["net_bps_per_trade"]==10
    r=trade(t,-np.ones(10),np.full(10,-.002),0,3,False,np.ones(2*HALF),t+1)
    assert r["trades"]==0
    r=trade(t,-np.ones(10),np.full(10,-.002),0,3,True,np.ones(2*HALF),t+1)
    assert r["shorts"]==4 and r["costs"]["10"]["net_bps_per_trade"]==10

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("micro-data"))
    p.add_argument("--out",type=Path,default=Path("harmonics-precursor-results"))
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test()
    else:run(a.source,a.out)
