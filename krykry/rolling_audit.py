"""Audit V1.2 without changing its selection or recalculating the return matrix."""
import json,math,time
from collections import defaultdict,Counter
from pathlib import Path
from datetime import timedelta,date
import numpy as np
from .rolling import load,candidates,Ranker,select,blend,PER,VERSION as SOURCE_VERSION
from .evolution import FAMILIES_ACTIVE
from .formulas import target_one,eligible_for,save_json
from .signals import COST
from .adaptive import classify,execute,START,HISTORY
from .seeds import FEE,SLIP,period_dates
from .settings import SITE

VERSION="1.2-audit"
WINDOWS=(30,90,365)
RANDOM_REPS=24

def key(c):return "BTC" if c is None else c["family"]+":"+str(c["seed"])

def mark(market,s,d):
    for k in range(4):
        day=str(date.fromisoformat(d)-timedelta(days=k))
        if day in market[s]:return market[s][day][0],k
    return 0.,4

def mental(market,target,a,b):
    """Independent scalar arithmetic from raw source records, no NumPy or execution engine."""
    parts=[]
    for s,w in target.items():
        if w<=0:continue
        p=market[s][a][0];q,stale=mark(market,s,b)
        ratio=q/p
        parts.append({"symbol":s,"weight":w,"entry":p,"exit":q,"stale_days":stale,"return_pct":100*(ratio-1),"contribution":w*(ratio-1)})
    invested=sum(p["weight"] for p in parts)
    assert invested<=1.000001 and invested>=0
    gross=1+sum(p["contribution"] for p in parts)
    net=1-invested+sum(p["weight"]*(p["exit"]/p["entry"])*COST for p in parts)
    return gross,net,parts

def controls(data,c,i,rng=None,reverse=False):
    if c is None:return {"BTCUSDT":1.}
    target=target_one(data,i,c);weights=list(w for w in target.values() if w>0)
    if not weights:return {}
    ok=eligible_for(data,i,c["family"],c["corr_max"])&np.isfinite(data["open"][i])
    if reverse:
        score=c["weights"]@data["matrix"][i]
        order=np.lexsort((np.arange(len(score)),score));picks=order[ok[order]][:len(weights)]
    else:picks=rng.choice(np.flatnonzero(ok),size=len(weights),replace=False)
    # Preserve actual distribution of weights; enforce BTC cap if applicable.
    return {data["symbols"][j]:min(w,.05) if c["family"]=="btc_cap5" and j==data["btc"] else w for j,w in zip(picks,weights)}

def summarize_final(values):
    v=np.array(values,float)
    return {"median":float(np.median(v)),"min":float(v.min()),"max":float(v.max()),"positive":int((v>1000).sum()),"n":len(v)}

def audit_phase(market,data,cfg,mat,ranker,lo,end,phase,window):
    a=START+timedelta(days=phase);dates=period_dates(a,end,7)
    targets={};reverse={};random=[{} for _ in range(RANDOM_REPS)];rng=np.random.default_rng(120030+phase*1000+window)
    ledger=[];errors=[];train=[];future=[];random_future=[];rank_corr=[];stats=Counter()
    # Ranker score is based strictly on completed labels; compare its top choice with the actual next return.
    for d,e in zip(dates,dates[1:]):
        i=data["di"][d];j=i-lo;score=ranker.score(j,window,"global");ids=select(score,1)
        target=blend(data,cfg,ids,i,1);targets[d]=target
        c=cfg[ids[0]] if ids else None
        reverse[d]=controls(data,c,i,reverse=True) if ids else {}
        for r in random:r[d]=controls(data,c,i,rng=rng) if ids else {}
        g,n,parts=mental(market,target,d,e)
        entry={"date":d,"exit_date":e,"formula":key(c) if ids else "cash","gross_factor":g,"net_factor":n,
               "train_score":float(score[ids[0]]) if ids else 0.,"parts":parts}
        stats["weeks"]+=1
        stats["missing_exit_positions"]+=sum(p["stale_days"]==4 for p in parts)
        stats["stale_exit_positions"]+=sum(0<p["stale_days"]<4 for p in parts)
        stats["extreme_loss_positions"]+=sum(p["return_pct"]<=-90 for p in parts)
        stats["extreme_gain_positions"]+=sum(p["return_pct"]>=900 for p in parts)
        stats["all_positions"]+=len(parts)
        if ids and j<len(mat) and (date.fromisoformat(e)-date.fromisoformat(d)).days==7:
            stored=float(mat[j,ids[0]]);scalar=math.log(max(1e-9,n));err=abs(stored-scalar)
            errors.append(err);entry["stored_log"]=stored;entry["scalar_log"]=scalar;entry["error"]=err
            train.append(float(score[ids[0]]));future.append(stored);random_future.append(float(np.median(mat[j])))
            x=score;y=mat[j]
            # Rank correlation with deterministic tie order; diagnostic only.
            rx=np.argsort(np.argsort(x,kind="stable"),kind="stable")
            ry=np.argsort(np.argsort(y,kind="stable"),kind="stable")
            rank_corr.append(float(np.corrcoef(rx,ry)[0,1]))
        ledger.append(entry)
    real=execute(market,targets,a,end)
    fee_free=execute(market,targets,a,end,fee=0)
    rev=execute(market,reverse,a,end)
    random_results=[execute(market,r,a,end,curve=False)["final"] for r in random]
    cv={r["date"]:r["value"] for r in real["curve"]}
    gross=net=1000.
    for e in ledger:
        gross*=e["gross_factor"];net*=e["net_factor"]
        e["mental_gross_equity"]=gross;e["mental_net_equity"]=net
        e["actual_entry_equity"]=cv[e["date"]];e["actual_exit_equity"]=cv[e["exit_date"]]
        e["actual_week_return_pct"]=100*(cv[e["exit_date"]]/max(cv[e["date"]],1e-12)-1)
    worst=sorted(ledger,key=lambda x:x["actual_week_return_pct"])[:8]
    errors=np.asarray(errors)
    out={"phase":phase,"window":window,"actual":real["final"],"no_commission":fee_free["final"],"mental_gross":gross,"mental_net":net,
      "reverse_assets":rev["final"],"random_matched":summarize_final(random_results),"random_values":random_results,
      "fees":real["fees"],"slippage":real["slippage"],"trades":real["trades"],"blocked_orders":real["blocked_orders"],
      "label_max_error":float(errors.max()) if len(errors) else None,"label_mismatch_count":int((errors>1e-5).sum()),
      "label_count":len(errors),"average_train_log":float(np.mean(train)),"average_future_log":float(np.mean(future)),
      "median_random_formula_log":float(np.mean(random_future)),"average_rank_correlation":float(np.mean(rank_corr)),
      "future_positive_fraction":float(np.mean(np.array(future)>0)),"stats":dict(stats),"worst_weeks":worst,"ledger":ledger}
    print("AUDIT PHASE",window,phase,"actual",round(real["final"],4),"mental gross/net",round(gross,4),round(net,4),
          "no commission",round(fee_free["final"],4),"random",round(out["random_matched"]["median"],2),"reverse",round(rev["final"],2),
          "label max error",out["label_max_error"],"rank corr",round(out["average_rank_correlation"],4),flush=True)
    return out

def main():
    t=time.monotonic();market,meta,nmeta,end,data,names=load()
    root=Path("rolling-artifacts");cfg=[];arr=[]
    lo=data["di"][str(HISTORY)];hi=data["di"][str(end)]-7
    for family in FAMILIES_ACTIVE:
        r=root/("rolling-"+family);x=json.loads((r/"meta.json").read_text());c=candidates(family,len(names))
        if x["version"]!=SOURCE_VERSION or x["family"]!=family or x["market"]!=meta or x["news"]!=nmeta or x["features"]!=names or x["ids"]!=[z["seed"] for z in c] or (x["lo"],x["hi"])!=(lo,hi):raise ValueError("invalid source artifact")
        a=np.load(r/"returns.npy")
        if a.shape!=(hi-lo+1,PER) or not np.isfinite(a).all():raise ValueError("invalid source matrix")
        cfg+=c;arr.append(a)
    op=data["open"][:,data["btc"]]
    mat=np.column_stack([*arr,np.log(op[lo+7:hi+8]/op[lo:hi+1]*COST).astype(np.float32)]);del arr
    cfg.append(None)
    close=np.asarray([market["BTCUSDT"].get(d,[np.nan,np.nan,0])[1] for d in data["dates"]])
    states=classify(close,data["breadth"])[lo:]
    ranker=Ranker(mat,states)
    previous=json.loads((SITE/"rolling.json").read_text())
    if previous["market"]!=meta or previous["news"]!=nmeta:raise ValueError("previous snapshot mismatch")
    prior={r["name"]:r for r in previous["rows"]}
    result=[];details=[]
    for w in WINDOWS:
        rows=[audit_phase(market,data,cfg,mat,ranker,lo,end,p,w) for p in range(7)]
        old=prior[f"global1_{w}"]["phases"]
        reproduction=max(abs(r["actual"]-o["final"]) for r,o in zip(rows,old))
        out={"window":w,"reproduction_max_error":reproduction,"label_count":sum(r["label_count"] for r in rows),
             "label_mismatches":sum(r["label_mismatch_count"] for r in rows),
             "max_label_error":max(r["label_max_error"] for r in rows),
             "stats":dict(sum((Counter(r["stats"]) for r in rows),Counter())),
             "random_matched":summarize_final([v for r in rows for v in r["random_values"]])}
        for k in ("actual","no_commission","mental_gross","mental_net","reverse_assets","fees","slippage","trades","blocked_orders",
                  "average_train_log","average_future_log","median_random_formula_log","average_rank_correlation","future_positive_fraction"):
            out[k]=float(np.median([r[k] for r in rows]))
        out["mental_geometric_week_pct"]=100*((out["mental_net"]/1000)**(1/np.median([r["stats"]["weeks"] for r in rows]))-1)
        result.append(out);details.extend(rows)
        print("AUDIT SUMMARY",json.dumps(out,sort_keys=True),flush=True)
        if reproduction>1e-5:print("REPRODUCTION MISMATCH",w,reproduction,flush=True)
        # Log actual raw data for the median-realized phase's three worst weeks.
        middle=sorted(rows,key=lambda r:r["actual"])[3]
        for e in middle["worst_weeks"][:3]:
            print("WORST WEEK",w,middle["phase"],e["date"],e["formula"],"actual",round(e["actual_week_return_pct"],3),
                  "raw",json.dumps(sorted(e["parts"],key=lambda p:p["contribution"])[:3]),flush=True)
    save_json(SITE/"rolling-audit.json",{"version":VERSION,"market":meta,"news":nmeta,"results":result,"details":details,
       "methodology":"Independent scalar weekly arithmetic from raw opening prices and target weights, gross/no fee and full roundtrip costs. Compare every stored selected return to scalar, exact replay against published phase values, exact execution with zero commission (slippage retained), reverse asset ranking and 24 matched random asset portfolios per phase. Cash, target counts and allocations inherited; BTC cap preserved (random allocations may differ slightly when BTC selected). Rank correlation uses deterministic ties and overlapping weekly labels; descriptive. No new search or provider downloads; these are retrospective diagnostics."})
    print("AUDIT VERIFIED",len(details),"phase/window comparisons","seconds",round(time.monotonic()-t,2),flush=True)
if __name__=="__main__":main()
