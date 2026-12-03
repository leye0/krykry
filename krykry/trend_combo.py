"""Fixed trend gates crossed with named portfolio selectors. Offline only."""
import json,time
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news
from .formulas import make_data,FEATURES,roll,lag,save_json
from .defensive import protect
from .recipes import ema
from .adaptive import execute

GATES=("none","ema5","ema10","ema20","asym5_2","vol_band","kama5","confirm5")
SELECTORS=("liquid","momentum30","lowvol","lowvol_mom","quiet_breakout","news_momentum","random")
PHASES=(0,3,6)
N=10

def hysteresis(dev,upper,lower,valid):
    state=np.zeros(dev.shape[1],bool);out=np.zeros(dev.shape,bool)
    for i in range(len(dev)):
        state=np.where(valid[i],np.where(dev[i]>upper[i],True,np.where(dev[i]<-lower[i],False,state)),False)
        out[i]=state
    return out

def kama(x,n=10):
    # KAMA: efficiency ratio over n days, fast=2, slow=30.
    out=np.full_like(x,np.nan);v=np.full(x.shape[1],np.nan)
    change=np.abs(x-lag(x,n));movement=roll(np.abs(x-lag(x,1)),n)*n
    er=np.divide(change,movement,out=np.zeros_like(x),where=np.isfinite(movement)&(movement>0))
    alpha=(np.clip(er,0,1)*(2/3-2/31)+2/31)**2
    for i,row in enumerate(x):
        v=np.where(np.isfinite(row),np.where(np.isfinite(v),v+alpha[i]*(row-v),row),np.nan)
        out[i]=v
    return out

def gates(close):
    with np.errstate(divide="ignore",invalid="ignore"):
        warm=lag(roll(np.where(np.isfinite(close),1.,np.nan),65),1)==1
        e=np.column_stack([ema(x,65) for x in close.T])
        dev=lag(close/e-1,1);valid=warm&np.isfinite(dev)
        const=lambda x:np.full_like(close,x)
        r=np.log(close)-lag(np.log(close),1)
        vol=lag(np.sqrt(np.maximum(0,roll(r*r,30)-roll(r,30)**2)),1)
        band=np.clip(2*vol,.02,.20)
        kdev=lag(close/kama(close)-1,1)
        e30=np.column_stack([ema(x,30) for x in close.T]);e120=np.column_stack([ema(x,120) for x in close.T])
        confirm=lag(e30/e120-1,1)>0
        fixed=hysteresis(dev,const(.05),const(.05),valid)
        return {"none":warm,"ema5":fixed,
          "ema10":hysteresis(dev,const(.10),const(.10),valid),
          "ema20":hysteresis(dev,const(.20),const(.20),valid),
          "asym5_2":hysteresis(dev,const(.05),const(.02),valid),
          "vol_band":hysteresis(dev,band,band,valid&np.isfinite(band)),
          "kama5":hysteresis(kdev,const(.05),const(.05),valid&np.isfinite(kdev)),
          "confirm5":fixed&confirm}

def make_targets(data,score,gate,start,end,phase,refill=False):
    # Rank weekly; exit any day when the individual asset gate turns off.
    # No re-entry or replacement until the next weekly selection.
    out={};picked=np.array([],dtype=int)
    for i in range(start,end):
        ok=data["eligible"][i]&gate[i]&np.isfinite(data["open"][i])
        if (i-start)%7==0:
            ids=np.flatnonzero(ok)
            picked=ids[np.lexsort((ids,-score[i,ids]))[:N]]
        else:
            picked=picked[ok[picked]]
        out[data["dates"][i]]={data["symbols"][j]:1/N for j in picked}
    return out

def describe(r,a,b,targets):
    v={x["date"]:x["value"] for x in r["curve"]};prev=1000.;annual={}
    for y in range(a.year,b.year+1):
        z=str(date(y+1,1,1)) if y<b.year else str(b)
        annual[str(y)]=100*(v[z]/max(prev,1e-12)-1);prev=v[z]
    return {"final":r["final"],"dd":r["drawdown_pct"],"fees":r["fees"],"trades":r["trades"],"annual":annual,"exposure":float(np.mean([sum(x.values()) for x in targets.values()]))}

def main():
    start=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    data=protect(make_data(market,news,end),"guard")
    close=np.full(data["open"].shape,np.nan)
    for j,s in enumerate(data["symbols"]):
        for day,b in market[s].items():
            if day in data["di"]:close[data["di"][day],j]=b[1]
    gs=gates(close);f={n:data["matrix"][:,k,:] for k,n in enumerate(FEATURES)}
    scores={"liquid":f["liquidity"],"momentum30":f["momentum_30"],"lowvol":-f["vol30"],
      "lowvol_mom":f["momentum_90"]-f["vol30"],"quiet_breakout":f["momentum_3"]-f["vol90"]+f["volume7"],
      "news_momentum":f["news7"]+f["momentum_7"],"random":np.random.default_rng(65105).random(close.shape)}
    periods=[]
    for first in (date(2023,3,7),date(2025,1,1)):
        rows=[]
        for sel in SELECTORS:
            for gate in GATES:
                phases=[]
                for phase in PHASES:
                    a=first+timedelta(days=phase);i,j=data["di"][str(a)],data["di"][str(end)]
                    targets=make_targets(data,scores[sel],gs[gate],i,j,phase)
                    r=describe(execute(market,targets,a,end,cadence=1),a,end,targets)
                    r["stress"]=execute(market,targets,a,end,cadence=1,fee=.008,curve=False)["final"];r["phase"]=phase;phases.append(r)
                row={"selector":sel,"gate":gate,"phases":phases,"worst":min(x["final"] for x in phases)}
                for k in ("final","dd","fees","trades","exposure","stress"):row[k]=float(np.median([x[k] for x in phases]))
                row["annual"]={y:float(np.median([x["annual"][y] for x in phases])) for y in phases[0]["annual"]}
                rows.append(row)
        # Single-asset BTC benchmarks with same warm-up and fees, no selection.
        btc=data["btc"];bench={}
        for gate in GATES:
            a=first;i,j=data["di"][str(a)],data["di"][str(end)]
            targets={data["dates"][k]:({"BTCUSDT":1.} if gs[gate][k,btc] else {}) for k in range(i,j)}
            if gate=="none":targets={str(a):{"BTCUSDT":1.}}
            bench[gate]=describe(execute(market,targets,a,end,cadence=10000 if gate=="none" else 1),a,end,targets)
        for row in rows:
            base=next(x for x in rows if x["selector"]==row["selector"] and x["gate"]=="none")
            row["paired_gain"]=float(np.median([a["final"]-b["final"] for a,b in zip(row["phases"],base["phases"])]))
        rows.sort(key=lambda r:-r["final"]);periods.append({"start":str(first),"end":str(end),"rows":rows,"btc":bench})
        print("COMBO SUMMARY",str(first),json.dumps({"count":len(rows),"profitable":sum(x["final"]>1000 for x in rows),"top":[{k:v for k,v in x.items() if k!="phases"} for x in rows[:10]],"btc":bench}),flush=True)
    save_json(SITE/"trend-combo.json",{"periods":periods,"market":meta,"news":nmeta,"methodology":"56 fixed combinations, three weekly entry offsets 0/3/6, daily gate exits, weekly entries, daily equal-weight maintenance via exact engine (including no-gate controls). Cap 10% per asset, no redistribution of empty slots. Guard >=1M lagged liquidity, partial delisting ledger, 65 consecutive prior closes. No tuning or data acquisition; all history already explored. Adaptive band is our approximation: twice prior 30-day daily log-volatility, clipped 2–20%; KAMA efficiency 10/fast2/slow30; confirm EMA30>EMA120. ADX omitted because high/low data unavailable. Random selector is one seeded baseline, not statistical evidence. No-gate comparison not exposure-matched; cash benchmark 1000. BTC benchmarks first date only."})
    print("COMBO VERIFIED",len(periods)*len(rows),"period-combinations",round(time.monotonic()-start,2),"seconds",flush=True)
if __name__=="__main__":main()
