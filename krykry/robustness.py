"""Retrospective falsification of locked formulas; no external data acquisition."""
import json,math,time
from collections import defaultdict
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE,days
from .multiyear import merge_market,merge_news,TRADE_START
from .formulas import make_data,target_one,eligible_for,exposure_at,FEATURES,verify,save_json
from .seeds import opening,period_dates,FEE,SLIP,MINIMUM,TRAIN,VALID,TEST

def replay(market,baskets,regime,a,b,cadence,weights,fee=FEE,keep_curve=False,lag=0):
    cash=1000.; holdings={}; marks={}; stale={}; peak=1000.; dd=0.; trades=0; costs=0.; slipcost=0.; turnover=0.; curve=[]; blocked=0
    attribution=defaultdict(float); exposure=[]; held=set(); previous_marks={}
    scheduled=set(period_dates(a,b,cadence)[:-1])
    for day in days(a,b):
        for s in holdings:
            p=opening(market,s,day)
            if p: marks[s]=p; stale[s]=0
            else: stale[s]=stale.get(s,0)+1
        def val(s): return holdings[s]*marks[s] if stale.get(s,0)<=3 else 0.
        for s in holdings:
            now=val(s); attribution[s]+=now-previous_marks.get(s,now)
        equity=cash+sum(val(s) for s in holdings)
        if day in scheduled:
            signal_day=(date.fromisoformat(day)-timedelta(days=lag)).isoformat()
            # Use the earlier signal, but current open for executable prices.
            want=target(baskets[signal_day],weights[regime[signal_day]],market,day)
            for s in sorted(holdings):
                p=opening(market,s,day)
                if not p: continue
                excess=holdings[s]*p-equity*want.get(s,0)
                gross=min(holdings[s]*p,max(0.,excess))
                if gross*(1-SLIP)<MINIMUM:
                    if gross>1e-9: blocked+=1
                    continue
                proceeds=gross*(1-SLIP); cost=proceeds*fee
                cash+=proceeds-cost; costs+=cost; slipcost+=gross-proceeds; turnover+=gross; trades+=1
                attribution[s]-=cost+gross-proceeds
                holdings[s]-=gross/p
                if holdings[s]<1e-12: del holdings[s]
            gaps=sorted(want,key=lambda s:(-(equity*want[s]-(val(s) if s in holdings else 0.)),s))
            for s in gaps:
                p=opening(market,s,day)
                gap=equity*want[s]-(val(s) if s in holdings else 0.)
                gross=min(max(0.,gap)*(1+SLIP),cash/(1+fee))
                if gross<MINIMUM or (s not in holdings and len(holdings)>=100):
                    if gap>1e-9: blocked+=1
                    continue
                q=gross/(p*(1+SLIP)); cost=gross*fee
                cash=max(0.,cash-gross-cost); holdings[s]=holdings.get(s,0.)+q; marks[s]=p; stale[s]=0
                trades+=1; costs+=cost; slipcost+=gross-q*p; turnover+=gross
                attribution[s]-=cost+gross-q*p
        equity=cash+sum(val(s) for s in holdings); peak=max(peak,equity); dd=max(dd,1-equity/peak)
        previous_marks={s:val(s) for s in holdings}; held.update(holdings)
        exposure.append((1-cash/equity if equity>0 else 0.,val('BTCUSDT')/equity if equity>0 and 'BTCUSDT' in holdings else 0.))
        if keep_curve: curve.append({"date":day,"value":round(equity,6),"cash":round(cash,6),"positions":len(holdings)})
    result={"final":round(equity,6),"return_pct":100*(equity/1000-1),"drawdown_pct":-100*dd,
            "fees":costs,"slippage":slipcost,"turnover":turnover,"trades":trades,"blocked_orders":blocked}
    if keep_curve: result["curve"]=curve
    result["attribution"]=dict(attribution); result["unique_assets"]=len(held)
    result["average_exposure"]=float(np.mean([x[0] for x in exposure])); result["average_btc_weight"]=float(np.mean([x[1] for x in exposure])); result["maximum_btc_weight"]=max(x[1] for x in exposure)
    if abs(sum(attribution.values())-(equity-1000))>1e-5*max(1,equity): raise ValueError("attribution does not reconcile")
    return result

def cfg(r):
    c=dict(r["config"]); c["weights"]=np.asarray(c["weights"],dtype=np.float32)
    return c

def run(market,data,c,a,b,fee=FEE,lag=0,random_seed=None,trace=False):
    if not trace and random_seed is None: return verify(market,data,c,a,b,fee=fee,lag=lag)
    baskets={};reg={}; rng=np.random.default_rng(random_seed)
    for day in period_dates(a,b,c["cadence"])[:-1]:
        j=data["di"][day];i=j-lag;signal_day=data["dates"][i]
        if random_seed is None: want=target_one(data,i,c,j)
        else:
            ok=eligible_for(data,i,c["family"],c["corr_max"])&np.isfinite(data["open"][j])
            picks=rng.permutation(np.flatnonzero(ok))[:c["n"]]
            w=exposure_at(c,data["breadth"][i])/c["n"]
            want={data["symbols"][k]:min(w,.05) if c["family"]=="btc_cap5" and k==data["btc"] else w for k in picks}
        baskets[signal_day]=[want]+[{}]*9;reg[signal_day]=0
    w=np.zeros((3,10));w[:,0]=1
    if trace: return replay(market,baskets,reg,a,b,c["cadence"],w,fee=fee,lag=lag,keep_curve=True)
    from .seeds import exact
    return exact(market,baskets,reg,a,b,c["cadence"],w,fee=fee,lag=lag)

def daily_log(curve):
    vals=np.asarray([1000.]+[p["value"] for p in curve])
    return np.diff(np.log(np.maximum(vals,1e-12)))

def distribution(values):
    x=np.asarray(values,dtype=float)
    return {"n":len(x),"min":float(x.min()),"p10":float(np.quantile(x,.1)),"median":float(np.median(x)),
            "p90":float(np.quantile(x,.9)),"max":float(x.max()),"positive_fraction":float(np.mean(x>1000))}

def robustness_stats(trace,btc_curve,seed):
    logs=daily_log(trace["curve"]); btc=daily_log(btc_curve)
    ranked=np.argsort(logs)[::-1]
    without={str(k):float(1000*np.exp(np.sum(np.delete(logs,ranked[:k])))) for k in (1,5,10,20)}
    top=[{"date":trace["curve"][i]["date"],"return_pct":float(100*np.expm1(logs[i]))} for i in ranked[:10]]
    contrib=sorted(trace["attribution"].items(),key=lambda x:-x[1])
    positive=sum(max(0,v) for _,v in contrib)
    # Paired circular block bootstrap of already observed daily log excess.
    # Conditional descriptive interval; no correction for search/selection.
    delta=logs-btc; rng=np.random.default_rng(seed);boot={}
    for block in (14,30,60):
        ix=(rng.integers(len(delta),size=(1000,math.ceil(len(delta)/block),1))+np.arange(block))%len(delta)
        sums=delta[ix.reshape(1000,-1)[:,:len(delta)]].sum(axis=1)
        boot[str(block)]={"relative_low_pct":float(100*np.expm1(np.quantile(sums,.025))),
            "relative_high_pct":float(100*np.expm1(np.quantile(sums,.975))),"positive_fraction":float(np.mean(sums>0))}
    return {"without_best_days":without,"top_days":top,"top_assets":contrib[:10],"worst_assets":contrib[-5:],
        "top1_positive_pnl_share":float(max(0,contrib[0][1])/positive) if positive else 0.,
        "top5_positive_pnl_share":float(sum(max(0,v) for _,v in contrib[:5])/positive) if positive else 0.,
        "bootstrap":boot,"daily_btc_correlation":float(np.corrcoef(logs,btc)[0,1]) if np.std(logs)>0 else None}

def compact(r):
    return {k:v for k,v in r.items() if k not in ("curve","attribution")}

def main():
    began=time.monotonic()
    published=json.loads((SITE/"formulas.json").read_text())
    if published["count"]!=100000: raise ValueError("expected full formula experiment")
    market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    if meta!=published["market"] or nmeta!=published["news"]: raise ValueError("frozen input mismatch")
    data=make_data(market,news,end);a=TRADE_START
    all_rows=[r for fam in published["families"] for r in fam["locked"]]
    periods=("train","validation","test","observed_2026")
    stable=sorted(all_rows,key=lambda r:(-sum(r[p]["final"]>1000 for p in periods),-min(r[p]["final"] for p in periods),-r["continuous"]["final"]))
    top=sorted(all_rows,key=lambda r:-r["continuous"]["final"])
    selected=[]; seen=set()
    for r in stable[:3]+top[:3]:
        k=(r["config"]["family"],r["config"]["seed"])
        if k not in seen: seen.add(k);selected.append(r)
    b0=market["BTCUSDT"][str(a)][0]
    btc_curve=[{"date":d,"value":1000*market["BTCUSDT"][d][0]/b0/(1+FEE)/(1+SLIP)} for d in days(a,end)]
    result=[]
    for index,r in enumerate(selected):
        c=cfg(r); seed=c["seed"]; name=c["family"]
        traced=run(market,data,c,a,end,trace=True)
        if abs(traced["final"]-r["continuous"]["final"])>.02: raise ValueError(f"replay mismatch {name}:{seed}")
        stats=robustness_stats(traced,btc_curve,seed)
        # Matched random asset selectors: same cadence, exposure, count,
        # correlation eligibility and BTC cap. Random seed is independent.
        null=[]; null_test=[]
        for k in range(128):
            null.append(run(market,data,c,a,end,random_seed=1000000+index*1000+k)["final"])
            null_test.append(run(market,data,c,*TEST,random_seed=2000000+index*1000+k)["final"])
        rng=np.random.default_rng(987654+seed);perturb=[]; perturb_test=[]
        for k in range(32):
            x=dict(c);w=c["weights"].copy(); active=w!=0
            w[active]*=1+rng.normal(0,.1 if k<16 else .25,size=int(active.sum()))
            x["weights"]=(w/np.sum(np.abs(w))).astype(np.float32)
            perturb.append(run(market,data,x,a,end)["final"]);perturb_test.append(run(market,data,x,*TEST)["final"])
        ablations=[]
        for i,w in enumerate(c["weights"]):
            if w==0 or np.count_nonzero(c["weights"])<2: continue
            x=dict(c);v=c["weights"].copy();v[i]=0;x["weights"]=(v/np.sum(np.abs(v))).astype(np.float32)
            ablations.append({"feature":FEATURES[i],"weight":float(w),"full":run(market,data,x,a,end)["final"],"test":run(market,data,x,*TEST)["final"]})
        # Is the market gate sufficient? Hold the same average exposure, remove ranking,
        # and separately retain the ranking but flatten the gate.
        flat=dict(c);flat["exposure"]=[float(np.mean(c["exposure"]))]*3
        reverse=dict(c);reverse["weights"]=-c["weights"]
        variants={"constant_exposure":run(market,data,flat,a,end)["final"],"reverse_ranking":run(market,data,reverse,a,end)["final"],
                  "lag1_full":run(market,data,c,a,end,lag=1)["final"],"fee80_full":run(market,data,c,a,end,fee=.008)["final"]}
        variants["phase_shift"]=[{"days":k,"final":run(market,data,c,a+timedelta(days=k),end)["final"]} for k in (1,2,3,7)]
        out={"config":r["config"],"published_annual":{p:r[p]["final"] for p in periods},"replay":compact(traced),"stats":stats,
             "random_full":distribution(null),"random_test":distribution(null_test),
             "random_full_percentile":float(np.mean(np.asarray(null)<=traced["final"])),
             "random_test_percentile":float(np.mean(np.asarray(null_test)<=r["test"]["final"])),
             "perturb_full":distribution(perturb),"perturb_test":distribution(perturb_test),"ablations":ablations,"variants":variants}
        result.append(out)
        print("ROBUST",name,seed,"full",traced["final"],"n",c["n"],"cadence",c["cadence"],"weights",[(FEATURES[i],round(float(w),4)) for i,w in enumerate(c["weights"]) if w],"exposure",c["exposure"],"cuts",c["cuts"],flush=True)
        print("AUDIT",seed,"random_percentiles",out["random_full_percentile"],out["random_test_percentile"],"perturb",out["perturb_full"],"without5",stats["without_best_days"]["5"],"top_assets",stats["top_assets"][:3],"variants",variants,flush=True)
        save_json(SITE/"robustness.json",{"version":"0.7","completed":len(result),"planned":len(selected),"rows":result,
          "methodology":"Exploratory post-selection audit of top three by stability and top three by total (deduplicated). Matched random controls are conditional, not search-adjusted p-values. Parameter perturbations and ablations are diagnostic only. Removing top days is a hypothetical attribution, not a tradable strategy. All four years previously examined. No prospective evidence.","seconds":time.monotonic()-began})
if __name__=="__main__": main()
