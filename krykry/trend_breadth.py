"""Breadth confirmation and cash reserve, retaining the existing event-driven engine."""
import json,time
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news
from .formulas import make_data,FEATURES,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .trend_positions import simulate,PHASES

POLICIES=("btc_only","breadth25_entry","breadth50_entry","breadth25_exit","breadth50_exit")
SELECTORS=("lowvol","lowvol_mom")
STAKES=(.1,.05)

def breadth(eligible,local,btc):
    # Prior-close signals and lagged liquidity only. Exclude BTC from breadth.
    e=eligible.copy();e[:,btc]=False
    return (e&local).sum(axis=1)/np.maximum(1,e.sum(axis=1))

def constraints(eligible,forced,btc_gate,b,policy):
    allow=btc_gate.copy();exit_ok=btc_gate.copy()
    if policy!="btc_only":
        cutoff=.25 if "25" in policy else .5
        breadth_ok=b>=cutoff
        allow &= breadth_ok
        if policy.endswith("_exit"):exit_ok &= breadth_ok
    return eligible&allow[:,None],forced|~exit_ok[:,None]

def main():
    started=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    d=protect(make_data(market,news,end),"guard");op=d["open"];close=np.full_like(op,np.nan);forced=np.zeros(op.shape,bool)
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:close[d["di"][day],j]=v[1]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    gs=gates(close);local=gs["ema20"];btc=d["btc"];b=breadth(d["eligible"],local,btc)
    f={n:d["matrix"][:,k,:] for k,n in enumerate(FEATURES)}
    scores={"lowvol":-f["vol30"],"lowvol_mom":f["momentum_90"]-f["vol30"]}
    periods=[];last=d["di"][str(end)]
    for first in (date(2023,3,7),date(2025,1,1)):
        rows=[]
        for sel in SELECTORS:
            for btc_filter in ("ema5","asym5_2"):
                for policy in POLICIES:
                    e,x=constraints(d["eligible"],forced,gs[btc_filter][:,btc],b,policy)
                    for stake in STAKES:
                        phases=[]
                        for phase in PHASES:
                            a=first+timedelta(days=phase);i=d["di"][str(a)]
                            args=(op,e,local,scores[sel],x,i,last,"active")
                            kw={"stake_fraction":None if stake==.1 else stake}
                            r=simulate(*args,**kw);stress=simulate(*args,fee=.008,**kw)
                            cv=r.pop("curve");r.pop("events");prev=1000.;r["annual"]={}
                            for y in range(a.year,end.year+1):
                                j=d["di"][str(date(y+1,1,1))] if y<end.year else last
                                r["annual"][str(y)]=100*(cv[j-i]/max(prev,1e-12)-1);prev=cv[j-i]
                            r["stress"]=stress["final"];r["phase"]=phase;phases.append(r)
                        row={"selector":sel,"btc_filter":btc_filter,"policy":policy,"stake":stake,"phases":phases,"worst":min(p["final"] for p in phases)}
                        for k in ("final","dd","fees","trades","exposure","positions","stress"):
                            row[k]=float(np.median([p[k] for p in phases]))
                        row["annual"]={y:float(np.median([p["annual"][y] for p in phases])) for y in phases[0]["annual"]}
                        rows.append(row)
        for r in rows:
            control=next(q for q in rows if q["selector"]==r["selector"] and q["btc_filter"]==r["btc_filter"] and q["policy"]=="btc_only" and q["stake"]==.1)
            r["paired_gain"]=float(np.median([p["final"]-q["final"] for p,q in zip(r["phases"],control["phases"])]))
        control=next(r for r in rows if r["selector"]=="lowvol_mom" and r["btc_filter"]=="ema5" and r["policy"]=="btc_only" and r["stake"]==.1)
        expected=2454.783005504505 if first.year==2023 else 857.8843166830691
        assert abs(control["final"]-expected)<1e-5,("baseline mismatch",control["final"],expected)
        # BTC/cash controls on exactly the same starts, no portfolio selection.
        bench={}
        for gf in ("ema5","asym5_2"):
            vals=[]
            for phase in PHASES:
                i=d["di"][str(first+timedelta(days=phase))]
                r=simulate(op[:,btc:btc+1],np.ones((len(op),1),bool),gs[gf][:,btc:btc+1],np.zeros((len(op),1)),np.zeros((len(op),1),bool),i,last,"active",n=1)
                vals.append(r["final"])
            bench[gf]=float(np.median(vals))
        bench["cash"]=1000.
        rows.sort(key=lambda r:-r["final"]);i=d["di"][str(first)]
        periods.append({"start":str(first),"end":str(end),"rows":rows,"btc":bench,"breadth":{"median":float(np.median(b[i:last])),"above25":float(np.mean(b[i:last]>=.25)),"above50":float(np.mean(b[i:last]>=.5))}})
        print("BREADTH SUMMARY",str(first),json.dumps({"count":len(rows),"profitable":sum(r["final"]>1000 for r in rows),"top":[{k:v for k,v in r.items() if k!="phases"} for r in rows[:8]],"btc":bench,"breadth":periods[-1]["breadth"]}),flush=True)
    save_json(SITE/"trend-breadth.json",{"periods":periods,"market":meta,"news":nmeta,"methodology":"40 fixed variants per period. Global BTC EMA65 ±5% or +5/-2% always forces exit on bearish regime. Local EMA65 ±20% and prior liquidity guard. Breadth = fraction of eligible non-BTC assets in active local EMA20 regime, uses lagged eligibility and prior closes. Require 25% or 50% for entries, or additionally force exit when breadth below threshold. 10 slots maximum, stakes 5% or 10% of marked equity at entry only, no rebalancing; existing weights may drift, reserve not guaranteed. Same costs, three offsets, stress fees doubled. Prior baseline exactly reproduced. BTC medians on same starts. Historical exploratory data already studied; no true holdout."})
    print("BREADTH VERIFIED",len(periods)*len(rows),"comparisons",round(time.monotonic()-started,2),"seconds",flush=True)
if __name__=="__main__":main()
