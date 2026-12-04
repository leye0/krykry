"""V1.3: concentration, point-in-time delisting guard and local validation ablation."""
import argparse,json,time
from pathlib import Path
from datetime import date,timedelta
import numpy as np
from .rolling import load,candidates,screen,Ranker,blend,select,PER
from .evolution import FAMILIES_ACTIVE
from .adaptive import execute,summarize,START,HISTORY
from .formulas import save_json
from .seeds import period_dates
from .settings import SITE
from .rolling_audit import summarize_final

VERSION="1.3"
# Verified public announcement, conservative start at next UTC date.
# https://www.binance.com/en/support/announcement/detail/f3cc64a8758d4bb394e0830e5b31da97
EVENTS={"AMBUSDT":"2025-02-18","CLVUSDT":"2025-02-18","STMXUSDT":"2025-02-18","VITEUSDT":"2025-02-18"}
VARIANTS=("cap","guard")
WINDOWS=(90,180,365)
REPS=12

def protect(data,variant):
    d={**data,"eligible":data["eligible"].copy()}
    if variant=="guard":
        d["eligible"] &= np.isfinite(data["liquidity"])&(data["liquidity"]>=1e6)
        for s,day in EVENTS.items():
            if s not in d["symbols"]:continue
            if day in d["di"]:i=d["di"][day]
            elif d["di"] and day<min(d["di"]):i=0
            elif d["di"] and day>max(d["di"]):continue
            else:raise ValueError("missing announcement date "+day)
            d["eligible"][i:,d["symbols"].index(s)]=False
    return d

def configs(family,size):
    return [{**c,"n":max(10,c["n"])} for c in candidates(family,size)]

def family_job(family):
    t=time.monotonic();market,meta,nmeta,end,data,names=load()
    lo=data["di"][str(HISTORY)];hi=data["di"][str(end)]-7
    root=Path("defensive-output");root.mkdir(exist_ok=True);cfg=configs(family,len(names))
    identity={"version":VERSION,"market":meta,"news":nmeta,"features":names,"family":family,"ids":[c["seed"] for c in cfg],"lo":lo,"hi":hi}
    p=root/"meta.json"
    if p.exists() and json.loads(p.read_text())!=identity:raise ValueError("checkpoint mismatch")
    save_json(p,identity)
    for v in VARIANTS:
        p=root/(v+".npy")
        if p.exists():
            x=np.load(p,mmap_mode="r")
            if x.shape!=(hi-lo+1,PER) or not np.isfinite(x).all():raise ValueError("bad checkpoint")
            print("RESUME",family,v,flush=True);continue
        x=screen(protect(data,v),cfg,lo,hi)
        tmp=root/"tmp.npy";np.save(tmp,x);tmp.replace(p)
        print("DEFENSIVE SCREEN",family,v,x.shape,"seconds",round(time.monotonic()-t,2),flush=True)

def score_interval(ranker,lo,hi):
    # Nonoverlapping observations within each of the seven calendar phases.
    rows=[]
    for p in ranker.phases:
        s,n=p.query(lo,hi)
        if n<2:raise ValueError("insufficient interval")
        rows.append(s/n)
    a=np.stack(rows)
    return .7*a.mean(axis=0)+.3*a.min(axis=0)

def local_select(ranker,i,w,k=5):
    # Training labels exit strictly before validation starts; validation labels exit before decision.
    cut=i-42;lo=i-w
    train=score_interval(ranker,lo,cut-7)
    val=score_interval(ranker,cut,i-7)
    order=np.lexsort((np.arange(len(train)),-train))[:100]
    # Local validation cannot promote candidates outside the training shortlist.
    s=np.minimum(train[order],val[order])
    o=np.lexsort((order,-s))[:k]
    return [int(order[j]) for j in o if s[j]>0]

def random_target(data,i,target,rng):
    # Equal-size, equal-weight-distribution, same exposure and eligible universe.
    # BTC excluded from random alts whenever it was absent from the strategy.
    weights=[w for s,w in target.items() if s!="BTCUSDT" and w>0]
    out={"BTCUSDT":target["BTCUSDT"]} if target.get("BTCUSDT",0)>0 else {}
    ok=data["eligible"][i]&np.isfinite(data["open"][i]);ok=ok.copy();ok[data["btc"]]=False
    choices=np.flatnonzero(ok)
    if len(choices)<len(weights):raise ValueError("random universe smaller than target")
    for j,w in zip(rng.choice(choices,len(weights),replace=False),weights):out[data["symbols"][j]]=w
    return out

def summary(rows):
    x=np.array([r["final"] for r in rows])
    return {"median":float(np.median(x)),"worst":float(x.min()),"best":float(x.max()),"positive_fraction":float(np.mean(x>1000)),
      "median_drawdown":float(np.median([r["drawdown_pct"] for r in rows])),"median_2025":float(np.median([r["2025_return_pct"] for r in rows])),
      "median_2026":float(np.median([r["2026_return_pct"] for r in rows])),"median_fees":float(np.median([r["fees"] for r in rows])),
      "average_target_exposure":float(np.mean([r["target_exposure"] for r in rows])),
      "max_target_weight":max(r["max_target_weight"] for r in rows),
      "phases":[{"phase":i,"final":r["final"],"drawdown_pct":r["drawdown_pct"]} for i,r in enumerate(rows)]}

def combine():
    t=time.monotonic();market,meta,nmeta,end,data,names=load()
    root=Path("defensive-artifacts");lo=data["di"][str(HISTORY)];hi=data["di"][str(end)]-7;cfg=[]
    for family in FAMILIES_ACTIVE:
        r=root/("defensive-"+family);x=json.loads((r/"meta.json").read_text());c=configs(family,len(names))
        if x!={"version":VERSION,"market":meta,"news":nmeta,"features":names,"family":family,"ids":[z["seed"] for z in c],"lo":lo,"hi":hi}:raise ValueError("artifact mismatch")
        cfg+=c
    out=[]
    for v in VARIANTS:
        d=protect(data,v);arrays=[np.load(root/("defensive-"+f)/(v+".npy")) for f in FAMILIES_ACTIVE]
        if any(x.shape!=(hi-lo+1,PER) or not np.isfinite(x).all() for x in arrays):raise ValueError("invalid matrix")
        matrix=np.column_stack(arrays);del arrays
        ranker=Ranker(matrix,np.array(["all"]*(len(data["dates"])-lo)))
        choices={}
        for i in range(data["di"][str(START)],data["di"][str(end)]):
            for w in WINDOWS:
                g=ranker.score(i-lo,w,"global")
                choices[i,w,"global"]=select(g,5)
                choices[i,w,"local"]=local_select(ranker,i-lo,w)
        for w in WINDOWS:
            for mode in ("global","local"):
                rows=[];random_rows=[];stress=[]
                for p in range(7):
                    a=START+timedelta(days=p);ds=period_dates(a,end,7)[:-1]
                    targets={day:blend(d,cfg,choices[d["di"][day],w,mode],d["di"][day],5) for day in ds}
                    # Target cap is not a hard intraperiod exposure cap.
                    assert all(sum(x.values())<=1.000001 and max(x.values(),default=0)<=.100001 for x in targets.values())
                    def run(baskets,fee=.004):
                        rr=summarize(execute(market,baskets,a,end,fee=fee),a,end,[])
                        rr["target_exposure"]=float(np.mean([sum(x.values()) for x in baskets.values()]))
                        rr["max_target_weight"]=max(max(x.values(),default=0) for x in baskets.values())
                        return rr
                    rows.append(run(targets));stress.append(run(targets,.008))
                    rng=np.random.default_rng(130001+p*1000+w)
                    random_rows.append([run({day:random_target(d,d["di"][day],target,rng) for day,target in targets.items()})["final"] for _ in range(REPS)])
                r=summary(rows);r.update(variant=v,window=w,mode=mode,name=f"{v}_{mode}_{w}",fee80=summary(stress),
                    random=summarize_final([x for y in random_rows for x in y]),
                    paired_random_gain=float(np.median([a["final"]-np.median(b) for a,b in zip(rows,random_rows)])))
                out.append(r)
                print("DEFENSIVE",json.dumps({k:r[k] for k in ("name","median","worst","median_2025","median_2026","median_drawdown","average_target_exposure","random","paired_random_gain")}),flush=True)
        del ranker,matrix
    old=json.loads((SITE/"rolling.json").read_text());audit=json.loads((SITE/"rolling-audit.json").read_text())
    if old["market"]!=meta or audit["market"]!=meta or old["news"]!=nmeta or audit["news"]!=nmeta:raise ValueError("old snapshot mismatch")
    by={r["name"]:r for r in out}
    for r in out:
        if r["variant"]=="guard":
            control=by[r["name"].replace("guard","cap",1)]
            r["paired_guard_gain"]=float(np.median([a["final"]-b["final"] for a,b in zip(r["phases"],control["phases"])]))
        if r["mode"]=="local":
            control=by[r["name"].replace("local","global",1)]
            r["paired_validation_gain"]=float(np.median([a["final"]-b["final"] for a,b in zip(r["phases"],control["phases"])]))
    # Quantify raw AMB records without assuming delisting means zero or guaranteed recovery.
    amb=market.get("AMBUSDT",{});bars=[{"date":d,"open":b[0],"close":b[1],"quote_volume":b[2]} for d,b in sorted(amb.items()) if "2025-02-16"<=d<="2025-03-10"]
    save_json(SITE/"defensive.json",{"version":VERSION,"market":meta,"news":nmeta,"count":len(cfg),"rows":out,"previous":old["rows"],"events":EVENTS,"amb_bars":bars,
       "methodology":"Same 20k seeds, minimum ten target slots, maximum 10% target per asset, exact engine. Guard adds lagged 30-day quote volume >=1m and four verified Binance delisting exclusions from Feb 18 2025. Event catalog partial; no assumed recovery of delisted assets, no future-derived exclusions. 90/180/365 day windows, top five, global vs training shortlist of 100 followed by purged 42-day validation. Both stages positive or cash. Random controls match target weights and BTC holding, 12 replicates per phase. Exact 7 phases, same fees and doubled-fee stress. Exclusions and thresholds retrospective, not prospective. Target caps do not constrain intraperiod drift."})
    assert len(out)==12
    print("DEFENSIVE VERIFIED",len(out),7,"phases","seconds",round(time.monotonic()-t,2),"AMB",json.dumps(bars),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=(*FAMILIES_ACTIVE,"combine"));a=p.parse_args()
    combine() if a.mode=="combine" else family_job(a.mode)
