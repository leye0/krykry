"""Transfer the unchanged BTC EMA65 +/-5% rule to independent spot assets."""
import json,time
from datetime import date,timedelta
from collections import defaultdict
import numpy as np
from .settings import DATA,SITE,days
from .multiyear import merge_market,FIRST
from .recipes import ema,stateful
from .adaptive import execute
from .formulas import save_json,roll,lag
from .seeds import FEE,SLIP

HORIZONS=(30,90,180,365,730)
BUY=1/((1+FEE)*(1+SLIP))
SELL=(1-FEE)*(1-SLIP)

def signal(close):
    return stateful(np.r_[np.nan,(close/ema(close,65)-1)[:-1]],.05,-.05)

def eligible(op,close,volume):
    # Eligibility at entry: current open exists, 65 prior consecutive daily closes,
    # and prior 30-day mean quote volume >= $1M. Never use final listing status.
    return np.isfinite(op)&(op>0)&(lag(roll(np.isfinite(close).astype(float)[:,None],65),1)[:,0]==1)&(lag(roll(volume[:,None],30),1)[:,0]>=1e6)

def rolling_factors(op,g,ok,h):
    # Exact proportional-cost all-in/out formula on contiguous quoted windows.
    # No minimum order or final liquidation, consistent with mark at exit open.
    # Future gaps are counted separately, not silently treated as observed returns.
    i=np.arange(len(op)-h);j=i+h
    previous=np.r_[False,g[:-1]]
    buy=g&~previous;sell=~g&previous
    valid=np.isfinite(op)&(op>0)
    logp=np.log(np.where(valid,op,1.))
    steps=np.where(g[:-1],np.diff(logp),0.)+buy[:-1]*np.log(BUY)+sell[:-1]*np.log(SELL)
    prefix=np.r_[0.,np.cumsum(steps)]
    gaps=np.r_[0,np.cumsum(~valid)]
    selected=ok[i]
    complete=selected&((gaps[j+1]-gaps[i])==0)
    # Start with cash regardless of asset's previous position.
    correction=(g[i]&previous[i])*np.log(BUY)-(~g[i]&previous[i])*np.log(SELL)
    strategy=np.exp((prefix[j]-prefix[i]+correction)[complete])
    hold=np.exp((logp[j]-logp[i])[complete])*BUY
    return strategy,hold,int(selected.sum()),int((selected&~complete).sum())

def stats(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if not len(a):return None
    return {"n":len(a),"ema_median":float(1000*np.median(a)),"hold_median":float(1000*np.median(b)),
      "ema_profit_pct":float(100*np.mean(a>1)),"hold_profit_pct":float(100*np.mean(b>1)),
      "ema_wins_pct":float(100*np.mean(a>b+1e-10)),"ema_p05":float(1000*np.quantile(a,.05)),
      "hold_p05":float(1000*np.quantile(b,.05)),"paired_median_gain":float(1000*np.median(a-b))}

def main():
    start=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);dates=list(days(FIRST,end));di={d:i for i,d in enumerate(dates)}
    periods=[(date(2023,3,7),end),(date(2024,1,1),date(2025,1,1)),(date(2025,1,1),end),(date(2025,1,1),date(2026,1,1)),(date(2026,1,1),end)]
    fixed=[{"start":str(a),"end":str(b),"rows":[]} for a,b in periods]
    rolling={h:{"ema":[],"hold":[],"eligible":0,"missing":0,"assets":0} for h in HORIZONS}
    per_asset=[]
    for s,bars in sorted(market.items()):
        op=np.full(len(dates),np.nan);cl=op.copy();vol=op.copy()
        for d,b in bars.items():
            if d in di:op[di[d]],cl[di[d]],vol[di[d]]=b
        ok=eligible(op,cl,vol);g=signal(cl);record={"symbol":s,"rolling":{}}
        # Fixed cohorts include later delistings and data gaps. Use existing exact engine.
        for (a,b),p in zip(periods,fixed):
            i,j=di[str(a)],di[str(b)]
            if not ok[i]:continue
            targets={d:({s:1.} if g[k] else {}) for k,d in enumerate(dates) if i<=k<j}
            m={s:bars}
            x=execute(m,targets,a,b,cadence=1,curve=False)
            y=execute(m,{str(a):{s:1.}},a,b,cadence=10000,curve=False)
            p["rows"].append({"symbol":s,"ema":x["final"],"hold":y["final"],"ema_dd":x["drawdown_pct"],"hold_dd":y["drawdown_pct"],"trades":x["trades"],"end_quote_missing":not bool(np.isfinite(op[j])),"gap_days":int((~np.isfinite(op[i:j+1])).sum())})
        for h in HORIZONS:
            a,b,n,missing=rolling_factors(op,g,ok,h)
            r=rolling[h];r["eligible"]+=n;r["missing"]+=missing
            if len(a):
                r["assets"]+=1;r["ema"].append(a);r["hold"].append(b)
                record["rolling"][str(h)]={**stats(a,b),"eligible":n,"missing":missing}
        if record["rolling"]:per_asset.append(record)
    for p in fixed:
        rows=p["rows"];a=np.array([r["ema"] for r in rows])/1000;b=np.array([r["hold"] for r in rows])/1000
        p["summary"]={**stats(a,b),"missing_end":sum(r["end_quote_missing"] for r in rows),"any_gap":sum(r["gap_days"]>0 for r in rows),"ema_dd_median":float(np.median([r["ema_dd"] for r in rows])),"hold_dd_median":float(np.median([r["hold_dd"] for r in rows]))}
        rows.sort(key=lambda r:-r["ema"]);btc=next((r for r in rows if r["symbol"]=="BTCUSDT"),None)
        print("TRANSFER FIXED",p["start"],p["end"],json.dumps(p["summary"]),"TOP",json.dumps(rows[:8]),"BTC",json.dumps(btc),flush=True)
        if p["start"]=="2025-01-01" and p["end"]==str(end):
            assert abs(btc["ema"]-1088.674096)<.00001 and abs(btc["hold"]-634.768391)<.00001
    out=[]
    for h,r in rolling.items():
        row={"horizon":h,**stats(np.concatenate(r["ema"]),np.concatenate(r["hold"])),"eligible":r["eligible"],"missing":r["missing"],"assets":r["assets"]}
        asset_rows=[s["rolling"][str(h)] for s in per_asset if str(h) in s["rolling"]]
        row["asset_median_win_pct"]=float(np.median([s["ema_wins_pct"] for s in asset_rows]))
        out.append(row);print("TRANSFER ROLLING",json.dumps(row),flush=True)
    save_json(SITE/"transfer.json",{"market":meta,"fixed":fixed,"rolling":out,"assets":per_asset,"methodology":"Same EMA65 ±5% hysteresis per asset, previous close to next open; no tuning. Entry eligibility uses 65 prior consecutive closes and prior 30-day mean quote volume >=1M. Not a diversified portfolio: separate $1000 investor per asset/date. Fixed cohorts exact engine include disappearing assets, stale marks <=3 days then zero conservative (not verified loss). Rolling proportional-cost calculation uses all daily starts with complete open quotes through exit; future missing windows explicitly counted and excluded, hence conditional and potentially biased. Rolling intervals overlap, not independent; pooled asset-date observations weight long-history assets more. No end liquidation fee, marked at exit open. Existing daily snapshot only, no stocks/ETFs."})
    print("TRANSFER VERIFIED",len(per_asset),"assets",round(time.monotonic()-start,2),"seconds",flush=True)
if __name__=="__main__":main()
