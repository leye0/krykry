"""Every complete investor entry window; original hybrid engine and frozen signals."""
import json,time
from datetime import date
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market
from .formulas import make_data,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising,forward
from .shock_hybrid import run
from .seeds import FEE,SLIP

HORIZONS=(30,90,180,365)
NAMES=("btc_hold","btc_ema","shock_only","dynamic","btc_ema_stress","dynamic_stress")
def compact(op,events,score,forced,btc):
    # Only BTC and assets that ever have an entry event can acquire holdings.
    # Preserve original symbol order and hence tie-breaking.
    keep=events.any(axis=0);keep[btc]=True
    return op[:,keep],events[:,keep],score[:,keep],forced[:,keep],int(keep[:btc].sum())

def metrics(cv):
    return float(cv[-1]),float(100*np.min(cv/np.maximum.accumulate(np.r_[1000.,cv])[1:]-1))

def one_window(args,gate,i,h):
    op,ev,score,forced,btc=args;j=i+h
    # BTC-only engine on single column. Passive includes entry costs and
    # final open mark, exactly like the established benchmark.
    p=op[i:j+1,btc]
    if not (np.isfinite(p)&(p>0)).all():raise ValueError("BTC incomplete")
    hold=1000*p/p[0]/((1+FEE)*(1+SLIP))
    result={"btc_hold":metrics(hold)}
    btc_args=(op[:,btc:btc+1],ev[:,btc:btc+1],score[:,btc:btc+1],forced[:,btc:btc+1],0)
    for name in NAMES[1:]:
        fee=.008 if name.endswith("_stress") else FEE
        strategy=name.removesuffix("_stress")
        a=btc_args if strategy=="btc_ema" else args
        r=run(*a,gate,i,j,strategy,fee=fee)
        result[name]=metrics(r["curve"])
    return result

def summarize(rows):
    a=np.array(rows,float);v=a[:,0];dd=a[:,1]
    return {"n":len(v),"mean":float(v.mean()),"median":float(np.median(v)),"p05":float(np.quantile(v,.05)),"p95":float(np.quantile(v,.95)),"worst":float(v.min()),"best":float(v.max()),"profit_pct":float(100*np.mean(v>1000+1e-7)),"loss_pct":float(100*np.mean(v<1000-1e-7)),"flat_pct":float(100*np.mean(np.abs(v-1000)<=1e-7)),"loss20_pct":float(100*np.mean(v<800)),"median_dd":float(np.median(dd)),"worst_dd":float(dd.min())}

def paired(a,b):
    delta=np.asarray(a)[:,0]-np.asarray(b)[:,0]
    return {"win_pct":float(100*np.mean(delta>1e-7)),"tie_pct":float(100*np.mean(np.abs(delta)<=1e-7)),"median_gain":float(np.median(delta)),"mean_gain":float(delta.mean()),"p05_gain":float(np.quantile(delta,.05))}

def main():
    started=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    d=protect(make_data(market,{},end),"guard");op=d["open"];close=np.full_like(op,np.nan);volume=close.copy();forced=np.zeros(op.shape,bool);btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:
                i=d["di"][day];close[i,j]=v[1];volume[i,j]=v[2]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    e=d["eligible"].copy();e[:,btc]=False;x=features(close,volume,e)
    active=e&(x["a3"]<=np.log(.95))&(x["shock"]<=-2)
    events=rising(active)&np.isfinite(op)&(op>0)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    events[:d["di"]["2023-05-01"]]=False;score=-x["shock"];gate=gates(close)["asym5_2"][:,btc]
    dates=np.array(d["dates"]);last=d["di"][str(end)];first=d["di"]["2023-03-07"]
    y=forward(op,3)[events&(dates>="2025-01-01")[:,None]&(np.arange(len(op))+3<len(op))[:,None]]
    assert len(y)==90 and np.isfinite(y).all() and abs(100*y.mean()-5.065396783089542)<1e-8
    args=compact(op,events,score,forced,btc)
    # Compare compressed simulation against the full engine and historical control.
    for i in (first,d["di"]["2025-01-01"],d["di"]["2026-01-01"]):
        a=run(op,events,score,forced,btc,gate,i,last,"dynamic")["curve"]
        b=run(*args,gate,i,last,"dynamic")["curve"]
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-8)
        if i==first:assert abs(b[-1]-3040.852812677513)<1e-5
    results=[]
    for h in HORIZONS:
        allrows=[];t=time.monotonic()
        for i in range(first,last-h+1):
            values=one_window(args,gate,i,h)
            allrows.append({"start":str(dates[i]),"end":str(dates[i+h]),"values":{k:list(v) for k,v in values.items()}})
        cohorts={}
        for label in ("all","2023","2024","2025","2026","2025+"):
            rr=[r for r in allrows if label=="all" or (r["start"]>="2025-01-01" if label=="2025+" else r["start"].startswith(label))]
            if not rr:continue
            vals={k:[r["values"][k] for r in rr] for k in NAMES}
            s={k:summarize(v) for k,v in vals.items()}
            pairs={"dynamic_vs_hold":paired(vals["dynamic"],vals["btc_hold"]),"dynamic_vs_ema":paired(vals["dynamic"],vals["btc_ema"]),"stress_vs_ema":paired(vals["dynamic_stress"],vals["btc_ema_stress"])}
            cohorts[label]={"n":len(rr),"stats":s,"pairs":pairs}
            print("ROLLING HYBRID",h,label,json.dumps(cohorts[label]),flush=True)
        results.append({"horizon":h,"cohorts":cohorts,"windows":allrows})
        print("ROLLING HORIZON VERIFIED",h,len(allrows),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
    save_json(SITE/"hybrid-rolling.json",{"horizons":results,"market":meta,"methodology":"Every complete calendar-day starting window from 2023-03-07; 30/90/180/365 days, same frozen signals and original chronological engine, 1000 USDT fresh capital per window. Alt signal starts May 1 2023. Original engine horizon convention: no new shock entries in final two days if due beyond endpoint, due shocks sold at endpoint, BTC marked at final open with no final liquidation or trading. This is a known investment horizon, not unconstrained live mark-to-market; no thresholds refitted. BTC hold includes buy fees/slippage. 0.4% fee each side, 0.1% slippage; stress both BTC EMA and dynamic fee 0.8%. Exclude incomplete future windows by design. All results grouped by entry date, windows overlap and are not independent. Cash threshold tolerance 1e-7. No new source data, no holdout. Compression validated against full simulation."})
    print("ROLLING HYBRID VERIFIED",sum(len(r["windows"]) for r in results),"investor windows",round(time.monotonic()-started,2),"seconds",flush=True)
if __name__=="__main__":main()
