"""Predeclared robustness checks. No optimization or real trades."""
import json, math, random, statistics
from datetime import date,timedelta
from .settings import DATA,SITE,START,days
from .backtest import features, simulate

def quantile(values,p):
    seq=sorted(values)
    if not seq: return None
    x=p*(len(seq)-1)
    i=int(x); j=min(i+1,len(seq)-1)
    return seq[i]+(seq[j]-seq[i])*(x-i)

def paired_bootstrap(a,b,seed=20261203,block=14,trials=500):
    # Paired circular moving-block bootstrap: preserve within-block dependence
    # and shared market days. Descriptive conditional interval, not proof of alpha.
    if [x["date"] for x in a]!=[x["date"] for x in b] or len(a)<block+1:
        return None
    if min(p["value"] for p in a+b)<=0: return None
    delta=[math.log(a[i]["value"]/a[i-1]["value"])-math.log(b[i]["value"]/b[i-1]["value"])
           for i in range(1,len(a))]
    n=len(delta); rng=random.Random(seed); sums=[]
    for _ in range(trials):
        v=[]
        while len(v)<n:
            k=rng.randrange(n)
            v.extend(delta[(k+j)%n] for j in range(block))
        sums.append(sum(v[:n]))
    return {"relative_growth_pct":100*math.expm1(sum(delta)),
            "ci_low_pct":100*math.expm1(quantile(sums,.025)),
            "ci_high_pct":100*math.expm1(quantile(sums,.975)),
            "block_days":block,"trials":trials,"initial_entry_cost_excluded":True}

def main():
    result=json.loads((SITE/"results.json").read_text())
    market=json.loads((DATA/"market.json").read_text())
    news=json.loads((DATA/"news.json").read_text()) if (DATA/"news.json").exists() else {}
    end=date.fromisoformat(result["market"]["actual_end"])
    cache={d:features(market,date.fromisoformat(d),news) for d in days(START-timedelta(days=2),end)}
    reference=[r for r in result["results"] if r["fee_bps"]==40]
    hold=next(r for r in reference if r["strategy"]=="A01_hold_liquid")
    random_returns=[]
    for seed in range(100):
        r=simulate(market,news,"A11_random",START,end,seed=seed,feature_cache=cache)
        random_returns.append(r["return_pct"])
    rows=[]
    for r in reference:
        mode=r["strategy"]
        delayed=simulate(market,news,mode,START,end,signal_lag=1,feature_cache=cache)
        mid=START+(end-START)//2
        first=simulate(market,news,mode,START,mid,feature_cache=cache)
        second=simulate(market,news,mode,mid,end,feature_cache=cache)
        rows.append({"strategy":mode,"return_pct":r["return_pct"],
                     "delayed_return_pct":delayed["return_pct"],
                     "random_percentile":100*sum(v<r["return_pct"] for v in random_returns)/len(random_returns),
                     "first_half_return_pct":first["return_pct"],"second_half_return_pct":second["return_pct"],
                     "paired_vs_liquid_hold":paired_bootstrap(r["curve"],hold["curve"])})
    audit={"disclaimer":"Exploratory checks; split halves are not independently validated holdout and bootstrap intervals are not corrected for multiple testing. Random control uses passive portfolios, not matched turnover.",
           "random_passive":{"n":len(random_returns),"returns_pct":random_returns,
             "q05":quantile(random_returns,.05),"median":quantile(random_returns,.5),"q95":quantile(random_returns,.95)},
           "rows":rows}
    (SITE/"audit.json").write_text(json.dumps(audit,allow_nan=False,separators=(",",":")))
    print("Audit: 100 passive controls and",len(rows),"delay/split/bootstrap checks")
if __name__=="__main__": main()
