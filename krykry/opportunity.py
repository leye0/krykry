"""Market census and deliberately clairvoyant portfolio laboratory, separated from causal imitation."""
import json,time
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news,TRADE_START
from .formulas import make_data,FEATURES,save_json
from .adaptive import execute
from .signals import COST
from .seeds import period_dates
from .defensive import protect

VERSION="1.4"
HORIZONS=(7,30,90)
START=date(2025,1,1)
SPLIT=date(2026,1,1)
PROFILES=("return","balanced","strict")

def cohort(data,i,kind):
    ok=np.isfinite(data["open"][i])&(data["open"][i]>0)
    if kind!="listed":ok &= data["eligible"][i]
    if kind=="liquid":ok &= data["liquidity"][i]>=1e6
    return np.flatnonzero(ok)

def outcomes(data,i,j,ids):
    entry=data["open"][i,ids];end=data["open"][j,ids]
    known=np.isfinite(end)
    v=np.where(known,end/entry*COST,0.)
    last=end.copy()
    for k in np.flatnonzero(~known):
        h=data["open"][i:j+1,ids[k]]
        last[k]=h[np.flatnonzero(np.isfinite(h))[-1]]
    return v,known,last/entry*COST

def census(data,a,b):
    i,j=data["di"][str(a)],data["di"][str(b)];out={}
    for kind in ("listed","eligible","liquid"):
        ids=cohort(data,i,kind);v,known,last=outcomes(data,i,j,ids)
        rows=[{"symbol":data["symbols"][k],"entry":float(data["open"][i,k]),"exit":float(data["open"][j,k]) if q else None,"final":float(1000*r),"missing_end":not bool(q),"last_quote_final":float(1000*l)} for k,r,q,l in zip(ids,v,known,last)]
        rows.sort(key=lambda r:-r["final"])
        out[kind]={"count":len(v),"profitable":int((v>1).sum()),"doubled":int((v>=2).sum()),"fivefold":int((v>=5).sum()),"tenfold":int((v>=10).sum()),"missing_end":int((~known).sum()),
            "equal_weight_final":float(1000*v.mean()),"median_final":float(1000*np.median(v)),"last_quote_sensitivity":float(1000*last.mean()),"oracle_top10":float(1000*np.mean(np.sort(v)[-10:])),"rows":rows}
    # Known-at-entry buy-and-hold baselines, arithmetic equal weights; <=10 names.
    ids=cohort(data,i,"liquid");bench={}
    for name in ("liquidity","momentum_7","momentum_30","momentum_90","vol30"):
        s=data["liquidity"][i,ids] if name=="liquidity" else data["matrix"][i,FEATURES.index(name),ids]
        if name=="vol30":s=-s
        ix=ids[np.lexsort((ids,-s))[:10]];v,_,_=outcomes(data,i,j,ix)
        bench[name]={"final":float(1000*v.mean()),"symbols":[data["symbols"][k] for k in ix]}
    return {"start":str(a),"end":str(b),"cohorts":out,"benchmarks":bench}

def oracle(data,i,j,ids,profile):
    # Intentionally future-aware. Complete future daily opens required.
    path=data["open"][i:j+1,ids];entry=path[0];ok=np.all(np.isfinite(path),axis=0)
    ratio=path/entry
    final=ratio[-1]*COST
    adverse=1-np.min(ratio,axis=0)
    dd=1-np.min(ratio/np.maximum.accumulate(ratio,axis=0),axis=0)
    if profile=="return":score=final-1
    elif profile=="balanced":
        score=final-1-dd;ok &= (adverse<=.20)&(dd<=.35)
    else:
        score=final-1-2*dd;ok &= (adverse<=.10)&(dd<=.20)
    score=np.where(ok&np.isfinite(score),score,-np.inf)
    order=np.lexsort((ids,-score))
    picks=order[score[order]>0][:10]
    return ids[picks],{"mean_adverse":float(np.mean(adverse[picks])) if len(picks) else 0.,"mean_drawdown":float(np.mean(dd[picks])) if len(picks) else 0.}

def basket(data,ids):
    return {data["symbols"][int(k)]:.1 for k in ids}

def fit(data,h,profile,stop):
    """Learn to distinguish oracle picks using only labels completed before stop.
    All dates used here are in 2023–24; one nonoverlapping sample per h days."""
    p=len(FEATURES);xx=np.zeros((p+1,p+1));xy=np.zeros(p+1);win=[];other=[];days=0;positive=0;total=0
    for i in range(data["di"][str(TRADE_START)],stop-h,h):
        ids=cohort(data,i,"liquid")
        if len(ids)<10:continue
        picked,_=oracle(data,i,i+h,ids,profile)
        if len(picked)==0:continue
        x=data["matrix"][i,:,ids].astype(float)
        if x.shape!=(len(ids),p):raise ValueError("matrix orientation")
        y=np.isin(ids,picked).astype(float);z=np.column_stack([np.ones(len(ids)),x])
        # Balanced classes, equal date weight. Positive label is oracle selection.
        w=np.where(y>0,.5/y.sum(),.5/max(1,(1-y).sum()))
        xx+=z.T@(w[:,None]*z);xy+=z.T@(w*y)
        win.append(x[y>0].mean(axis=0));other.append(x[y==0].mean(axis=0))
        positive+=int(y.sum());total+=len(y);days+=1
    if days<3:raise ValueError("not enough historical oracle decisions")
    penalty=np.eye(p+1)*max(1,days*.05);penalty[0,0]=1e-9
    coef=np.linalg.solve(xx+penalty,xy)
    return coef,{"dates":days,"positive_labels":positive,"total_labels":total,
        "features":[{"name":name,"coefficient":float(coef[k+1]),"oracle_minus_other_mean_rank":float(np.mean(win,axis=0)[k]-np.mean(other,axis=0)[k])} for k,name in enumerate(FEATURES)]}

def learned(data,i,ids,coef):
    s=coef[0]+data["matrix"][i,:,ids]@coef[1:]
    order=np.lexsort((ids,-s))
    return ids[order[s[order]>.5][:10]]

def metrics(r):
    return {k:r[k] for k in ("final","return_pct","drawdown_pct","fees","trades")}

def run_lab(market,data,end,h,profile,coef,phase):
    a=START+timedelta(days=phase);ds=period_dates(a,end,h);targets={x:{} for x in ("oracle","imitation","momentum","liquidity","random")};rng=np.random.default_rng(14001+h*10+phase)
    overlap=[];precision=[];diag=[];sample=[]
    for d,e in zip(ds,ds[1:]):
        i,j=data["di"][d],data["di"][e];ids=cohort(data,i,"liquid")
        op,info=oracle(data,i,j,ids,profile);lp=learned(data,i,ids,coef)
        mp=ids[np.lexsort((ids,-data["matrix"][i,FEATURES.index("momentum_30"),ids]))[:10]]
        qp=ids[np.lexsort((ids,-data["liquidity"][i,ids]))[:10]]
        rp=rng.choice(ids,min(len(lp),len(ids)),replace=False)
        for name,ix in zip(targets,(op,lp,mp,qp,rp)):targets[name][d]=basket(data,ix)
        hits=len(set(op)&set(lp));overlap.append(hits/max(1,len(op)));precision.append(hits/max(1,len(lp)));diag.append(info)
        sample.append({"date":d,"exit":e,"oracle":[data["symbols"][k] for k in op],"imitation":[data["symbols"][k] for k in lp],"oracle_risk":info})
    rows={k:metrics(execute(market,t,a,end,cadence=h,curve=False)) for k,t in targets.items()}
    rows["btc"]=metrics(execute(market,{str(a):{"BTCUSDT":1.}},a,end,cadence=10000,curve=False))
    return {"phase":phase,"rows":rows,"recall":float(np.mean(overlap)),"precision":float(np.mean(precision)),
      "oracle_average_adverse":float(np.mean([x["mean_adverse"] for x in diag])),"oracle_average_asset_dd":float(np.mean([x["mean_drawdown"] for x in diag])),"decisions":sample}

def main():
    t=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    data=make_data(market,news,end)
    periods=[(TRADE_START,date(2024,1,1)),(date(2024,1,1),START),(START,SPLIT),(SPLIT,end),(START,end),(TRADE_START,end)]
    inventory=[]
    for a,b in periods:
        r=census(data,a,b);inventory.append(r)
        for kind,x in r["cohorts"].items():print("CENSUS",a,b,kind,json.dumps({k:v for k,v in x.items() if k!="rows"}),"TOP",json.dumps(x["rows"][:5]),flush=True)
    save_json(SITE/"opportunity.json",{"version":VERSION,"market":meta,"news":nmeta,"periods":inventory,
      "methodology":"Start-date listed, eligible, and liquid universes. Open-to-open net full roundtrip cost. Missing final quote shown separately and valued at zero only as conservative scenario; last-quote sensitivity is not executable recovery. Equal-weight all-name arithmetic hypothetical, ignores 100-position and minimum-order limits. Oracle top ten is hindsight, not predictive. Fixed ten-name liquidity/momentum/low volatility baselines use prior known ranks."})
    # Causal eligibility including partial known delisting announcements.
    data=protect(data,"guard");stop=data["di"][str(START)];labs=[]
    for h in HORIZONS:
        for profile in PROFILES:
            coef,fitinfo=fit(data,h,profile,stop)
            phases=[run_lab(market,data,end,h,profile,coef,p) for p in range(7)]
            summary={}
            for k in phases[0]["rows"]:
                x=[r["rows"][k] for r in phases];v=np.array([r["final"] for r in x])
                summary[k]={"median":float(np.median(v)),"worst":float(v.min()),"median_drawdown":float(np.median([r["drawdown_pct"] for r in x]))}
            row={"horizon":h,"profile":profile,"summary":summary,"fit":fitinfo,"precision":float(np.mean([r["precision"] for r in phases])),"recall":float(np.mean([r["recall"] for r in phases])),"phases":phases}
            labs.append(row)
            print("ORACLE",h,profile,json.dumps(summary),"PRECISION",row["precision"],"RECALL",row["recall"],"FEATURES",json.dumps(sorted(fitinfo["features"],key=lambda f:-abs(f["coefficient"]))[:5]),flush=True)
    save_json(SITE/"oracle.json",{"version":VERSION,"market":meta,"news":nmeta,"labs":labs,"methodology":"Oracle deliberately uses future endpoint and complete path of daily opens. Up to ten assets, 10% target each, remaining cash, prior 30-day liquidity >=1m and partial dated delisting guard. Return profile ranks future net gain; balanced penalizes future asset drawdown, requires <=20% adverse excursion and <=35% daily-open drawdown; strict <=10% and <=20% respectively. Not a mathematical maximum nor a true risk limit (intraday risk and drift unbounded). Ridge imitation learns oracle selection from completed 2023–24 blocks only; fixed model tested 2025–26, no future input in imitation. Random comparator matches imitation number of positions; momentum/liquidity fully invested up to ten. Seven start offsets (0–6 days, not all 30/90 phases). Exact execution fees, not prospective evidence. All history previously examined."})
    print("OPPORTUNITY VERIFIED",len(inventory),len(labs),"seconds",round(time.monotonic()-t,2),flush=True)
if __name__=="__main__":main()
