"""Random portfolio distributions: vectorized screen, exact chronological verification."""
import math, json, time
from datetime import date,timedelta
from collections import defaultdict
import numpy as np
from .settings import DATA,SITE,days
from .storage import atomic_json
from .multiyear import merge_market,merge_news,TRADE_START
from .backtest import features

COUNT=20000
CADENCES=(1,7,14,30)
SLEEVES=("cash","BTC","liquid","lowvol","mom7","mom30","reversal","pullback","news","defensive")
FEE=.004; SLIP=.001; MINIMUM=1.
TRAIN=(TRADE_START,date(2024,1,1))
VALID=(date(2024,1,1),date(2025,1,1))
TEST=(date(2025,1,1),date(2026,1,1))

def config(seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    cadence=CADENCES[int(rng.integers(len(CADENCES)))]
    # Common altcoin distribution, independent BTC/cash exposure by regime.
    alpha=float(np.exp(rng.uniform(-2,1)))
    alt=rng.dirichlet(np.full(8,alpha))
    exposure=np.sort(rng.uniform(0,1,3))
    btc=rng.uniform(0,1,3)
    # Include high-BTC and sparse allocations in the search, without forcing them.
    if seed%5==0: btc=1-rng.uniform(0,.25,3)
    if seed%7==0: exposure[2]=1.
    w=np.zeros((3,10))
    for k in range(3):
        w[k,0]=1-exposure[k]; w[k,1]=exposure[k]*btc[k]; w[k,2:]=exposure[k]*(1-btc[k])*alt
    return cadence,w

def build_sleeves(market,news,start,end):
    baskets={}; regime={}
    for day in days(start,end):
        d=date.fromisoformat(day); f=features(market,d,news)
        breadth=sum(v["m30"]>0 for v in f.values())/max(1,len(f))
        regime[day]=0 if breadth<.35 else 1 if breadth<.55 else 2
        def top(key,eligible=None):
            return sorted((s for s in f if s!="BTCUSDT" and (eligible is None or eligible(s))),key=lambda s:(-key(f[s]),s))[:12]
        picks=[top(lambda v:v["liquid"]),top(lambda v:v["stability"]),top(lambda v:v["m7"]),
               top(lambda v:v["m30"]),top(lambda v:-v["m7"]),
               top(lambda v:-v["m7"],lambda s:f[s]["m30"]>0 and f[s]["m7"]<0),
               top(lambda v:v["news"],lambda s:f[s]["news"]>0),
               top(lambda v:v["stability"],lambda s:f[s]["m30"]>0)]
        # 8*12 altcoins + BTC => <=97 target assets. Missing assets leave cash.
        baskets[day]=[{},{"BTCUSDT":1.}]+[{s:1/12 for s in p} for p in picks]
    return baskets,regime

def period_dates(a,b,cadence):
    out=[]; d=a
    while d<b: out.append(d.isoformat()); d+=timedelta(days=cadence)
    return out+[b.isoformat()]

def opening(market,s,d):
    bar=market.get(s,{}).get(d)
    return bar[0] if bar else None

def screen_inputs(market,baskets,regime,a,b,cadence):
    dates=period_dates(a,b,cadence); ret=[]; changes=[]; regimes=[]; previous=[{} for _ in SLEEVES]
    for d,e in zip(dates,dates[1:]):
        row=[]; change=[]
        for old,new in zip(previous,baskets[d]):
            valid={s:w for s,w in new.items() if opening(market,s,d)}
            row.append(sum(w*((opening(market,s,e) or 0)/opening(market,s,d)-1) for s,w in valid.items()))
            change.append(sum(abs(valid.get(s,0)-old.get(s,0)) for s in set(old)|set(valid)))
        ret.append(row); changes.append(change); regimes.append(regime[d])
        previous=[{s:w for s,w in new.items() if opening(market,s,d)} for new in baskets[d]]
    return np.asarray(ret),np.asarray(changes),np.asarray(regimes)

def screen_batch(weights,inputs):
    returns,changes,regimes=inputs
    w=weights[:,regimes,:].transpose(1,0,2)
    gross=np.einsum("tbs,ts->tb",w,returns)
    prev=np.concatenate((np.zeros_like(w[:1]),w[:-1]),axis=0)
    # Approximate turnover: sleeve internal changes plus shifts in allocations.
    # Excludes drift and cross-sleeve netting; never presented as executable P&L.
    churn=np.einsum("tbs,ts->tb",np.minimum(w,prev),changes)+np.abs(w[:,:,1:]-prev[:,:,1:]).sum(axis=2)
    net=np.maximum(1e-9,1+gross-(FEE+SLIP)*churn)
    log=np.cumsum(np.log(net),axis=0)
    peak=np.maximum.accumulate(np.maximum(log,0),axis=0)
    dd=1-np.exp(np.min(log-peak,axis=0))
    return log[-1],dd

def target(basket,w,market,day):
    dest=defaultdict(float)
    for allocation,sleeve in zip(w,basket):
        for s,p in sleeve.items():
            if opening(market,s,day): dest[s]+=float(allocation)*p
    return {s:p for s,p in dest.items() if p>1e-12}

def exact(market,baskets,regime,a,b,cadence,weights,fee=FEE,keep_curve=False,lag=0,trace=False):
    cash=1000.; holdings={}; marks={}; stale={}; peak=1000.; dd=0.; trades=0; costs=0.; slipcost=0.; turnover=0.; curve=[]; blocked=0
    attribution=defaultdict(float); exposure=[]; held=set(); previous_marks={}
    scheduled=set(period_dates(a,b,cadence)[:-1])
    for day in days(a,b):
        for s in holdings:
            p=opening(market,s,day)
            if p: marks[s]=p; stale[s]=0
            else: stale[s]=stale.get(s,0)+1
        def val(s): return holdings[s]*marks[s] if stale.get(s,0)<=3 else 0.
        if trace:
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
                if trace: attribution[s]-=cost+gross-proceeds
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
                if trace: attribution[s]-=cost+gross-q*p
        equity=cash+sum(val(s) for s in holdings); peak=max(peak,equity); dd=max(dd,1-equity/peak)
        if trace:
            previous_marks={s:val(s) for s in holdings}; held.update(holdings)
            exposure.append((1-cash/equity if equity>0 else 0.,val('BTCUSDT')/equity if equity>0 and 'BTCUSDT' in holdings else 0.))
        if keep_curve: curve.append({"date":day,"value":round(equity,6),"cash":round(cash,6),"positions":len(holdings)})
    result={"final":round(equity,6),"return_pct":100*(equity/1000-1),"drawdown_pct":-100*dd,
            "fees":costs,"slippage":slipcost,"turnover":turnover,"trades":trades,"blocked_orders":blocked}
    if keep_curve: result["curve"]=curve
    if trace:
        result["attribution"]=dict(attribution); result["unique_assets"]=len(held)
        result["average_exposure"]=float(np.mean([x[0] for x in exposure])); result["average_btc_weight"]=float(np.mean([x[1] for x in exposure])); result["maximum_btc_weight"]=float(max(x[1] for x in exposure))
        if abs(sum(attribution.values())-(equity-1000))>1e-5*max(1,equity): raise ValueError("attribution does not reconcile")
    return result

def quality(log,dd,btc_log):
    return log-btc_log-.5*dd

def exact_quality(r,btc):
    return quality(math.log(max(r["final"],1e-9)/1000),-r["drawdown_pct"]/100,math.log(btc["final"]/1000))

def main():
    began=time.monotonic()
    market,meta=merge_market(DATA); end=date.fromisoformat(meta["actual_end"]); news,nmeta=merge_news(DATA,end)
    baskets,regime=build_sleeves(market,news,TRADE_START-timedelta(days=1),end)
    periods={"train":TRAIN,"validation":VALID,"test":TEST,"observed_2026":(TEST[1],end),"continuous":(TRADE_START,end)}
    btcw=np.zeros((3,10)); btcw[:,1]=1
    # Exact buy-and-hold BTC uses a single initial buy; cadence longer than period.
    benchmarks={name:exact(market,baskets,regime,a,b,10000,btcw,keep_curve=name=="continuous") for name,(a,b) in periods.items()}
    cfg=[config(seed) for seed in range(COUNT)]
    rows=[]
    for cadence in CADENCES:
        seeds=[i for i,(c,w) in enumerate(cfg) if c==cadence]
        ti=screen_inputs(market,baskets,regime,*TRAIN,cadence)
        vi=screen_inputs(market,baskets,regime,*VALID,cadence)
        for at in range(0,len(seeds),512):
            ids=seeds[at:at+512]; w=np.asarray([cfg[s][1] for s in ids])
            tl,td=screen_batch(w,ti); vl,vd=screen_batch(w,vi)
            ts=quality(tl,td,math.log(benchmarks["train"]["final"]/1000))
            vs=quality(vl,vd,math.log(benchmarks["validation"]["final"]/1000))
            for i,s in enumerate(ids):
                rows.append({"seed":s,"cadence":cadence,"train_score":float(ts[i]),"validation_score":float(vs[i]),
                             "train_final_approx":float(1000*np.exp(tl[i])),"validation_final_approx":float(1000*np.exp(vl[i])),
                             "train_dd_approx":float(-100*td[i]),"validation_dd_approx":float(-100*vd[i])})
    print("SCREEN",len(rows),"seconds",round(time.monotonic()-began,2),flush=True)
    # Only 2023 selects the first shortlist. 2024 validation narrows it.
    shortlist=sorted(rows,key=lambda r:(-r["train_score"],r["seed"]))[:256]
    shortlist=sorted(shortlist,key=lambda r:(-min(r["train_score"],r["validation_score"]),r["seed"]))[:48]
    checked=[]
    for r in shortlist:
        seed=r["seed"]; cadence,w=cfg[seed]
        tr=exact(market,baskets,regime,*TRAIN,cadence,w)
        va=exact(market,baskets,regime,*VALID,cadence,w)
        score=min(exact_quality(tr,benchmarks["train"]),exact_quality(va,benchmarks["validation"]))
        checked.append({"seed":seed,"cadence":cadence,"weights":w.tolist(),"train":tr,"validation":va,"selection_score":score})
    locked=sorted(checked,key=lambda r:(-r["selection_score"],r["seed"]))[:12]
    print("LOCKED",[(r["seed"],round(r["selection_score"],4)) for r in locked],flush=True)
    # No re-ranking or filtering by test/2026/full-period outcomes.
    for r in locked:
        cadence,w=cfg[r["seed"]]
        for name in ("test","observed_2026","continuous"):
            a,b=periods[name]
            r[name]=exact(market,baskets,regime,a,b,cadence,w,keep_curve=name=="continuous")
        r["test_delay"]=exact(market,baskets,regime,*TEST,cadence,w,lag=1)
        r["test_high_fee"]=exact(market,baskets,regime,*TEST,cadence,w,fee=.008)
        r["beats_btc_test"]=r["test"]["final"]>benchmarks["test"]["final"]
        print("SEED",r["seed"],"train",round(r["train"]["final"],2),"val",round(r["validation"]["final"],2),
              "test",round(r["test"]["final"],2),"2026",round(r["observed_2026"]["final"],2),
              "full",round(r["continuous"]["final"],2),"dd",round(r["continuous"]["drawdown_pct"],2),flush=True)
    SITE.mkdir(exist_ok=True)
    atomic_json(SITE/"seed-screen.json",{"count":COUNT,"rows":rows})
    atomic_json(SITE/"seeds.json",{"version":"0.5","count":COUNT,"sleeves":SLEEVES,"market":meta,"news":nmeta,
        "periods":{k:[str(a),str(b)] for k,(a,b) in periods.items()},"benchmarks":benchmarks,
        "checked":checked,"locked":locked,"screen_seconds_and_exact_total":time.monotonic()-began,
        "methodology":"Random PCG64 seed per candidate; fixed common altcoin distribution, monotonic exposure across 3 breadth regimes, independent BTC shares, 1/7/14/30 day rebalance. Approximate vectorized screen ignores drift/cross-sleeve netting; exact fills with 1 USDT minimum, 0.4% fee and 0.1% slippage, max 100 actual holdings. 2023 train, 2024 validation, 2025 test previously visible in broad benchmarks, 2026 already studied. No prospective proof, no test-based reranking."})
if __name__=="__main__": main()
