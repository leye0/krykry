"""Global BTC regime applied to independent EMA20-band positions, no rebalancing."""
import json,time
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news
from .formulas import make_data,FEATURES,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .trend_positions import simulate,PHASES
from .adaptive import execute

POLICIES=("none","asym_entry","asym_exit","ema5_entry","ema5_exit")
SELECTORS=("lowvol","lowvol_mom","liquid","random")

def constraints(eligible,forced,global_gate,policy):
    if policy=="none":return eligible,forced
    allowed=global_gate[:,None]
    return eligible&allowed, (forced|~allowed) if policy.endswith("_exit") else forced

def run(op,eligible,local,score,forced,global_gate,policy,start,end,fee=.004,n=10,trace=False):
    e,x=constraints(eligible,forced,global_gate,policy)
    return simulate(op,e,local,score,x,start,end,"active",n=n,fee=fee,trace=trace)

def main():
    started=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    d=protect(make_data(market,news,end),"guard");op=d["open"];close=np.full_like(op,np.nan);forced=np.zeros(op.shape,bool)
    for j,s in enumerate(d["symbols"]):
        for day,b in market[s].items():
            if day in d["di"]:close[d["di"][day],j]=b[1]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    gs=gates(close);local=gs["ema20"];btc=d["btc"];f={n:d["matrix"][:,k,:] for k,n in enumerate(FEATURES)}
    scores={"lowvol":-f["vol30"],"lowvol_mom":f["momentum_90"]-f["vol30"],"liquid":f["liquidity"],"random":np.random.default_rng(65105).random(op.shape)}
    # Keep the prior universe and sizing exactly unchanged for paired controls, including BTC eligibility.
    global_gates={p:gs["asym5_2" if p.startswith("asym") else "ema5"][:,btc] for p in POLICIES}
    periods=[];last=d["di"][str(end)]
    for first in (date(2023,3,7),date(2025,1,1)):
        rows=[]
        for sel in SELECTORS:
            for policy in POLICIES:
                phases=[]
                for phase in PHASES:
                    a=first+timedelta(days=phase);i=d["di"][str(a)]
                    args=(op,d["eligible"],local,scores[sel],forced,global_gates[policy],policy,i,last)
                    r=run(*args);stress=run(*args,fee=.008)
                    cv=r.pop("curve");r.pop("events");prev=1000.;r["annual"]={}
                    for y in range(a.year,end.year+1):
                        j=d["di"][str(date(y+1,1,1))] if y<end.year else last
                        r["annual"][str(y)]=100*(cv[j-i]/max(prev,1e-12)-1);prev=cv[j-i]
                    r["stress"]=stress["final"];r["phase"]=phase;phases.append(r)
                row={"selector":sel,"policy":policy,"phases":phases,"worst":min(p["final"] for p in phases)}
                for k in ("final","dd","fees","trades","exposure","positions","stress"):
                    row[k]=float(np.median([p[k] for p in phases]))
                row["annual"]={y:float(np.median([p["annual"][y] for p in phases])) for y in phases[0]["annual"]}
                rows.append(row)
        for row in rows:
            base=next(r for r in rows if r["selector"]==row["selector"] and r["policy"]=="none")
            row["paired_gain"]=float(np.median([p["final"]-q["final"] for p,q in zip(row["phases"],base["phases"])]))
        expected=1602.5090090772505 if first.year==2023 else 657.4432780087358
        control=next(r for r in rows if r["selector"]=="lowvol" and r["policy"]=="none")
        assert abs(control["final"]-expected)<1e-5,("prior baseline mismatch",control["final"],expected)
        bench={"hold":execute(market,{str(first):{"BTCUSDT":1.}},first,end,cadence=10000,curve=False)["final"],"cash":1000.}
        i=d["di"][str(first)]
        for gate in ("asym5_2","ema5"):
            r=simulate(op[:,btc:btc+1],np.ones((len(op),1),bool),gs[gate][:,btc:btc+1],np.zeros((len(op),1)),np.zeros((len(op),1),bool),i,last,"active",n=1)
            bench[gate]=r["final"]
        rows.sort(key=lambda r:-r["final"]);periods.append({"start":str(first),"end":str(end),"rows":rows,"btc":bench})
        print("REGIME SUMMARY",str(first),json.dumps({"count":len(rows),"profitable":sum(r["final"]>1000 for r in rows),"rows":[{k:v for k,v in r.items() if k!="phases"} for r in rows],"btc":bench}),flush=True)
    save_json(SITE/"trend-regime.json",{"periods":periods,"market":meta,"news":nmeta,"methodology":"20 fixed variants per period. All local EMA65 ±20% active position strategies reuse prior no-rebalance simulator and exact prior baselines. Global BTC EMA65 +5/-2 or ±5, based on previous close. Entry policies forbid new buys while global gate off, preserve existing positions until own exit. Exit policies additionally attempt full sale when global gate off; no synthetic sales on missing quotes. Same fees and guard, 10 slots, 10% entry stake, same seeded random selection and universe including BTC. Positions can drift above entry weight. Three start offsets, doubled-fee stress. All data retrospective; no new download or optimization. BTC benchmarks first start only."})
    print("REGIME VERIFIED",len(periods)*len(rows),"comparisons",round(time.monotonic()-started,2),"seconds",flush=True)
if __name__=="__main__":main()
