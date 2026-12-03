"""V0.8: rank the same 100k formulas over every rebalance phase."""
import argparse,json,math,time
from collections import defaultdict
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news,TRADE_START
from .formulas import FAMILIES,PER_FAMILY,FEATURES,config,make_data,screen_group,verify,serial,save_json
from .seeds import TRAIN,VALID,TEST,FEE,SLIP

VERSION="0.8"
def starts(a,b,cadence):
    if cadence<1 or (b-a).days<cadence: raise ValueError("period too short for every phase")
    return [a+timedelta(days=p) for p in range(cadence)]

def summarize(logs,dds):
    """Inputs [phase, seed]; robust score uses median and lower decile."""
    logs=np.asarray(logs,dtype=float); dds=np.asarray(dds,dtype=float)
    if logs.ndim!=2 or logs.shape!=dds.shape or not np.all(np.isfinite(logs)) or not np.all(np.isfinite(dds)):
        raise ValueError("invalid phase results")
    adjusted=logs-.5*dds
    finals=1000*np.exp(logs)
    return {"score":.5*np.median(adjusted,axis=0)+.5*np.quantile(adjusted,.1,axis=0),
            "median":np.median(finals,axis=0),"p10":np.quantile(finals,.1,axis=0),
            "worst":finals.min(axis=0),"best":finals.max(axis=0),
            "positive_fraction":np.mean(finals>1000,axis=0),"median_drawdown":-100*np.median(dds,axis=0),
            "worst_drawdown":-100*dds.max(axis=0)}

def screen_all(data,configs,a,b):
    groups=defaultdict(list)
    for c in configs: groups[(c["family"],c["cadence"],c["n"])].append(c)
    result={}
    for group in groups.values():
        for at in range(0,len(group),256):
            batch=group[at:at+256]; cadence=batch[0]["cadence"]
            logs=[]; dds=[]
            for start in starts(a,b,cadence):
                l,d=screen_group(data,batch,start,b); logs.append(l);dds.append(d)
            summary=summarize(logs,dds)
            for i,c in enumerate(batch):
                result[c["seed"]]={k:float(v[i]) for k,v in summary.items()}
                result[c["seed"]]["phases"]=cadence
        print("SCREEN GROUP",group[0]["family"],group[0]["cadence"],group[0]["n"],len(group),"done",flush=True)
    return result

def exact_all(market,data,c,a,b,fee=FEE,lag=0):
    rows=[]
    for p,start in enumerate(starts(a,b,c["cadence"])):
        r=verify(market,data,c,start,b,fee=fee,lag=lag)
        rows.append({"phase":p,"first_trade_date":str(start),"final":r["final"],"drawdown_pct":r["drawdown_pct"],
                     "fees":r["fees"],"trades":r["trades"]})
    l=np.array([[math.log(max(1e-9,r["final"])/1000)] for r in rows])
    d=np.array([[-r["drawdown_pct"]/100] for r in rows])
    summary={k:float(v[0]) for k,v in summarize(l,d).items()}
    summary["phases"]=rows
    return summary

def order(c,train,validation=None):
    a=train[c["seed"]]
    score=a["score"] if validation is None else min(a["score"],validation[c["seed"]]["score"])
    return (-score,c["seed"])

def check_family(obj,family,market_meta=None,news_meta=None):
    if obj["version"]!=VERSION or obj["family"]!=family or obj["count"]!=PER_FAMILY:
        raise ValueError("wrong family checkpoint")
    if market_meta is not None and (obj["market"]!=market_meta or obj["news"]!=news_meta):
        raise ValueError("frozen inputs mismatch")
    if len(obj["screen"])!=PER_FAMILY or [r["seed"] for r in obj["screen"]]!=list(range(PER_FAMILY)):
        raise ValueError("missing seed scores")
    if len(obj["checked"])!=48 or len(obj["locked"])!=12: raise ValueError("missing finalists")
    for r in obj["locked"]:
        c=r["config"]
        if c["family"]!=family: raise ValueError("wrong finalist family")
        for name in ("train","validation","test","observed_2026","continuous","test_delay","test_high_fee"):
            p=r[name]["phases"]
            if len(p)!=c["cadence"] or [x["phase"] for x in p]!=list(range(c["cadence"])):
                raise ValueError("incomplete phase coverage")
    return obj

def main():
    p=argparse.ArgumentParser();p.add_argument("family",choices=FAMILIES);p.add_argument("--output",default="site/phase-family.json")
    args=p.parse_args();family=args.family
    from pathlib import Path
    path=Path(args.output); t=time.monotonic()
    market,meta=merge_market(DATA); end=date.fromisoformat(meta["actual_end"]); news,nmeta=merge_news(DATA,end)
    if path.exists():
        check_family(json.loads(path.read_text()),family,meta,nmeta)
        print("RESUME",family,"complete; zero formulas recomputed",flush=True);return
    data=make_data(market,news,end)
    periods={"train":TRAIN,"validation":VALID,"test":TEST,"observed_2026":(TEST[1],end),"continuous":(TRADE_START,end)}
    btc={name:1000*market["BTCUSDT"][str(b)][0]/market["BTCUSDT"][str(a)][0]/(1+FEE)/(1+SLIP) for name,(a,b) in periods.items()}
    cfg=[config(family,s) for s in range(PER_FAMILY)]
    tr=screen_all(data,cfg,*TRAIN)
    shortlist=sorted(cfg,key=lambda c:order(c,tr))[:256]
    va=screen_all(data,shortlist,*VALID)
    ranked=sorted(shortlist,key=lambda c:order(c,tr,va))[:48]
    checked=[]
    for c in ranked:
        x=exact_all(market,data,c,*TRAIN); y=exact_all(market,data,c,*VALID)
        checked.append({"config":serial(c),"train":x,"validation":y,"selection_score":min(x["score"],y["score"])})
    locked=sorted(checked,key=lambda r:(-r["selection_score"],r["config"]["seed"]))[:12]
    print("LOCKED",family,[r["config"]["seed"] for r in locked],flush=True)
    # Freeze the selection before looking at 2025 or 2026.
    for r in locked:
        c=cfg[r["config"]["seed"]]
        for name in ("test","observed_2026","continuous"): r[name]=exact_all(market,data,c,*periods[name])
        r["test_delay"]=exact_all(market,data,c,*TEST,lag=1)
        r["test_high_fee"]=exact_all(market,data,c,*TEST,fee=.008)
        print("PHASE",family,c["seed"],"cadence",c["cadence"],"n",c["n"],
              "median",round(r["continuous"]["median"],2),"worst",round(r["continuous"]["worst"],2),
              "positive",round(r["continuous"]["positive_fraction"],3),"2025",round(r["test"]["median"],2),
              "2026",round(r["observed_2026"]["median"],2),flush=True)
    rows=[{"seed":s,"train":tr[s],"validation":va.get(s)} for s in range(PER_FAMILY)]
    obj={"version":VERSION,"family":family,"count":PER_FAMILY,"features":FEATURES,"market":meta,"news":nmeta,
         "btc":btc,"screen":rows,"checked":checked,"locked":locked,"seconds":time.monotonic()-t}
    save_json(path,obj)
    check_family(json.loads(path.read_text()),family,meta,nmeta)
    print("FAMILY VERIFIED",family,PER_FAMILY,"seconds",round(time.monotonic()-t,2),flush=True)

if __name__=="__main__": main()
