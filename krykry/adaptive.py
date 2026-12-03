"""V1.1: chronological rolling expert selection, with matched regime ablation."""
import json,math,time
from pathlib import Path
from collections import Counter
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE,days
from .multiyear import merge_market,merge_news
from .formulas import make_data,target_one,save_json
from .evolution import extend,catalog,pad,FAMILIES_ACTIVE
from .seeds import exact,period_dates,FEE,SLIP

VERSION="1.1"
START=date(2025,1,1); HISTORY=date(2024,1,1); SPLIT=date(2026,1,1)
WINDOWS=(30,60,90,180,365)
SWITCH=(7,28)
CADENCE=7
REGIMES=("strong_bull","mild_bull","sideways","mild_bear","crash","recovery")

def classify(btc_close,breadth):
    """All inputs for day i are prior close or earlier; six fixed rules."""
    states=[]
    for i,b in enumerate(breadth):
        if i<31 or not np.all(np.isfinite(btc_close[[i-1,i-8,i-31]])):
            states.append("sideways");continue
        r7=btc_close[i-1]/btc_close[i-8]-1
        r30=btc_close[i-1]/btc_close[i-31]-1
        if r7<=-.10 or r30<=-.25: s="crash"
        elif r30<-.08 and r7>=.04:s="recovery"
        elif r30>=.15 and b>=.60:s="strong_bull"
        elif r30>=.04 and b>=.45:s="mild_bull"
        elif r30<=-.04 or b<=.35:s="mild_bear"
        else:s="sideways"
        states.append(s)
    return np.asarray(states)

def load_pool(meta,nmeta,names):
    phase=json.loads(Path("site/phases.json").read_text())
    evo=json.loads(Path("site/evolution.json").read_text())
    for o in (phase,evo):
        if o["market"]!=meta or o["news"]!=nmeta:raise ValueError("snapshot mismatch")
    pool={}
    # Frozen 2023/24 selected experts only; no ranking on 2025/26.
    for o in (phase,evo):
        for family in o["families"]:
            if family["family"] not in FAMILIES_ACTIVE:continue
            if o is evo and family["features"]!=names:raise ValueError("feature dictionary mismatch")
            for r in family["locked"]:
                c=r["config"];key=c["family"]+":"+str(c["seed"])
                x=pad(c,len(names)) if o is phase else {**c,"weights":np.asarray(c["weights"],np.float32)}
                x["cadence"]=CADENCE
                if key in pool:
                    if not np.array_equal(pool[key]["weights"],x["weights"]):raise ValueError("duplicate config mismatch")
                else:pool[key]=x
    if len(pool)<48:raise ValueError("insufficient experts")
    return pool

def choose(logs,states,i,window,mode):
    """logs[:, j] is realized return ending at open j. Exclude j>=i.
    Conditional scores shrink to the global estimate, never use future labels."""
    lo=max(1,i-window); x=logs[:,lo:i]
    if x.shape[1]<max(8,int(.8*window)):raise ValueError("insufficient rolling history")
    mu=x.mean(axis=1);risk=x.std(axis=1)
    score=mu-.25*risk
    if mode=="regime":
        mask=states[lo-1:i-1]==states[i]
        n=int(mask.sum())
        if n>=5:
            sub=x[:,mask];conditional=sub.mean(axis=1)-.25*sub.std(axis=1)
            weight=n/(n+20.)
            score=(1-weight)*score+weight*conditional
    return int(np.argmax(score))

def make_baskets(data,pool,dates):
    out={}
    for key,c in pool.items():
        out[key]={d:target_one(data,data["di"][d],c) for d in dates}
    out["cash"]={d:{} for d in dates}
    out["BTC"]={d:{"BTCUSDT":1.} for d in dates}
    return out

def execute(market,targets,a,b,curve=True,fee=FEE,cadence=CADENCE):
    w=np.zeros((3,10));w[:,0]=1
    baskets={d:[x]+[{}]*9 for d,x in targets.items()};reg={d:0 for d in baskets}
    return exact(market,baskets,reg,a,b,cadence,w,fee=fee,keep_curve=curve)

def summarize(r,a,b,selection):
    cv=r["curve"];vals={x["date"]:x["value"] for x in cv}
    boundary=vals[str(SPLIT)]
    return {**{k:v for k,v in r.items() if k!="curve"},
      "2025_return_pct":100*(boundary/1000-1),
      "2026_return_pct":100*(r["final"]/max(boundary,1e-12)-1),
      "selection":dict(Counter(selection)),
      "curve":cv}

def phase_run(market,data,pool,states,end,phase):
    a=START+timedelta(days=phase)
    # Same weekly phase throughout shadow history and test.
    history=HISTORY+timedelta(days=(a-HISTORY).days%CADENCE)
    timeline=period_dates(history,end,CADENCE)[:-1]
    targets=make_baskets(data,pool,timeline)
    keys=["cash","BTC"]+sorted(pool)
    shadow_dates=list(days(history,end));lookup={d:i for i,d in enumerate(shadow_dates)}
    local_states=states[data["di"][str(history)]:data["di"][str(end)]+1]
    logs=[]
    for key in keys:
        r=execute(market,targets[key],history,end)
        vals=np.array([1000.]+[v["value"] for v in r["curve"]])
        logs.append(np.diff(np.log(np.maximum(vals,1e-9))))
    logs=np.asarray(logs)
    # Verify that realized log series align with the day indices.
    assert logs.shape==(len(keys),len(shadow_dates))
    test_dates=period_dates(a,end,CADENCE)[:-1];first=lookup[str(a)]
    # All fixed expert selection uses 2024 shadow performance only.
    fixed=choose(logs,local_states,first,365,"global")
    rows={}
    def run(name,selected,fee=FEE):
        want={d:targets[keys[i]][d] for d,i in zip(test_dates,selected)}
        rr=execute(market,want,a,end,fee=fee)
        rows[name]=summarize(rr,a,end,[keys[i] for i in selected])
    run("fixed_2024",[fixed]*len(test_dates))
    run("cash",[0]*len(test_dates))
    # Passive BTC is one purchase, no recurring rebalance.
    rr=execute(market,{str(a):{"BTCUSDT":1.}},a,end,cadence=10000)
    rows["btc_hold"]=summarize(rr,a,end,["BTC"])
    # Fixed seed 9042 reference, regardless of the 2024 winner.
    if "no_btc:9042" in keys:run("fixed_9042",[keys.index("no_btc:9042")]*len(test_dates))
    for window in WINDOWS:
        for switch in SWITCH:
            for mode in ("global","regime"):
                selected=[];last=None
                for k,d in enumerate(test_dates):
                    i=lookup[d]
                    if k%(switch//CADENCE)==0:last=choose(logs,local_states,i,window,mode)
                    selected.append(last)
                name=f"{mode}_{window}_{switch}"
                run(name,selected)
                # Stress execution fees only; same chosen sequence.
                run(name+"_fee80",selected,.008)
    print("PHASE VERIFIED",phase,"experts",len(keys),"policies",len(rows),flush=True)
    return {"phase":phase,"start":str(a),"fixed_expert":keys[fixed],"rows":rows}

def aggregate(phases):
    names=sorted(phases[0]["rows"])
    if any(sorted(p["rows"])!=names for p in phases):raise ValueError("inconsistent policies")
    result=[]
    for name in names:
        rows=[p["rows"][name] for p in phases]
        x=np.asarray([r["final"] for r in rows])
        result.append({"name":name,"median":float(np.median(x)),"worst":float(x.min()),"best":float(x.max()),
          "positive_fraction":float(np.mean(x>1000)),"median_drawdown":float(np.median([r["drawdown_pct"] for r in rows])),
          "median_2025":float(np.median([r["2025_return_pct"] for r in rows])),
          "median_2026":float(np.median([r["2026_return_pct"] for r in rows])),
          "median_fees":float(np.median([r["fees"] for r in rows])),
          "median_trades":float(np.median([r["trades"] for r in rows])),
          "selection":dict(sum((Counter(r["selection"]) for r in rows),Counter())),
          "phases":[{"phase":p["phase"],"final":r["final"],"drawdown_pct":r["drawdown_pct"]} for p,r in zip(phases,rows)]})
    # Pairwise phase-matched effect, not just a difference of medians.
    by={r["name"]:r for r in result}
    for r in result:
        name=r["name"]
        if name.startswith("regime_"):
            control=by[name.replace("regime_","global_",1)]
            delta=np.array([a["final"]-b["final"] for a,b in zip(r["phases"],control["phases"])])
            r["paired_regime_gain"]={"median":float(np.median(delta)),"wins":int((delta>0).sum())}
        if name.startswith(("regime_","global_")):
            control=by["fixed_2024"]
            delta=np.array([a["final"]-b["final"] for a,b in zip(r["phases"],control["phases"])])
            r["paired_fixed_gain"]={"median":float(np.median(delta)),"wins":int((delta>0).sum())}
    return result

def main():
    t=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    raw=make_data(market,news,end);rules=catalog(Path("signal-parents"),meta,nmeta);data,names=extend(raw,rules)
    pool=load_pool(meta,nmeta,names)
    close=np.asarray([market["BTCUSDT"].get(d,[np.nan,np.nan,0])[1] for d in data["dates"]])
    states=classify(close,data["breadth"])
    root=Path("adaptive-output");root.mkdir(exist_ok=True);phases=[]
    for p in range(CADENCE):
        path=root/f"phase-{p}.json"
        if path.exists():
            obj=json.loads(path.read_text())
            if obj["version"]!=VERSION or obj["market"]!=meta or obj["news"]!=nmeta or obj["phase"]["phase"]!=p:
                raise ValueError("checkpoint mismatch")
            phase=obj["phase"]
        else:
            phase=phase_run(market,data,pool,states,end,p)
            save_json(path,{"version":VERSION,"market":meta,"news":nmeta,"phase":phase})
        phases.append(phase)
    rows=aggregate(phases)
    for r in sorted(rows,key=lambda r:-r["median"]):
        print("ADAPTIVE",r["name"],"median",round(r["median"],2),"worst",round(r["worst"],2),
              "2025",round(r["median_2025"],2),"2026",round(r["median_2026"],2),"dd",round(r["median_drawdown"],2),
              "regime_gain",r.get("paired_regime_gain"),"fixed_gain",r.get("paired_fixed_gain"),flush=True)
    out={"version":VERSION,"market":meta,"news":nmeta,"start":str(START),"end":str(end),
      "experts":len(pool),"windows":WINDOWS,"switch":SWITCH,"regimes":dict(Counter(states[data["di"][str(START)]:])),
      "rows":rows,"seconds":time.monotonic()-t,
      "methodology":"Frozen V0.8/V1.0 experts selected only in 2023–24; all use weekly cadence for matched comparisons. Shadow exact accounts start in January 2024, independent of real portfolio. At each weekly or 28-day selection, use only realized daily log returns ending strictly before decision open, 30/60/90/180/365 days. Global score mean minus 0.25 standard deviation; conditional score shrunk to global, minimum 5 observations. Six predetermined regimes from prior BTC close and breadth. Cash and weekly BTC targets compete as experts; passive BTC benchmark single purchase. All seven phases start January 2025 with common end. 2026 return chained from Jan 1 equity, no reset. Fees stress uses same selection. No new prices/news, no prospective proof: archive and all evaluation years already studied; report all policies, no claim winner is deployable."}
    save_json(SITE/"adaptive.json",out)
    assert len(json.loads((SITE/"adaptive.json").read_text())["rows"])==44
    print("ADAPTIVE VERIFIED",len(rows),"policies",len(phases),"phases","seconds",round(time.monotonic()-t,2),flush=True)
if __name__=="__main__":main()
