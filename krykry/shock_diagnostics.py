"""Dissect the existing volatility shock without optimizing a portfolio."""
import json,time
from datetime import date
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market
from .formulas import make_data,FEATURES,save_json,lag,roll
from .defensive import protect
from .trend_combo import gates
from .reversal_events import reversal_candidates
from .signal_events import HORIZONS,rising,forward,summarize,stats,COST
from .seeds import SLIP

def features(close,volume,eligible):
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(np.where(close>0,close,np.nan))
        r=lc-lag(lc,1)
        a3=lag(roll(r,3)*3,1)
        sigma=lag(np.sqrt(np.maximum(0,roll(r*r,30)-roll(r,30)**2)),4)
        shock=np.divide(a3,sigma*np.sqrt(3),out=np.full_like(a3,np.nan),where=sigma>1e-8)
        liquidity=lag(roll(volume,30),4)
        v3=lag(roll(volume,3),1)
        ratio=np.divide(v3,liquidity,out=np.full_like(v3,np.nan),where=liquidity>0)
        # Prior-close three-day market drawdown breadth, known before entry.
        good=eligible&np.isfinite(a3)
        breadth=(good&(a3<=np.log(.95))).sum(axis=1)/np.maximum(1,good.sum(axis=1))
        return {"shock":shock,"a3":a3,"liquidity":liquidity,"volume_ratio":ratio,"breadth":breadth,"last_day":lag(r,1)}

def strata(events,x,bull):
    z=x["shock"];liq=x["liquidity"];v=x["volume_ratio"];b=x["breadth"][:,None];last=x["last_day"]
    # Exclusive bins within each dimension; never refit thresholds.
    masks={
      "baseline":np.ones_like(events),
      "severity_2_to_3":(z<=-2)&(z>-3),
      "severity_3_to_4":(z<=-3)&(z>-4),
      "severity_4_plus":z<=-4,
      "liquidity_under_5m":liq<5e6,
      "liquidity_5_to_20m":(liq>=5e6)&(liq<20e6),
      "liquidity_20m_plus":liq>=20e6,
      "volume_under_1x":v<1,
      "volume_1_to_2x":(v>=1)&(v<2),
      "volume_2x_plus":v>=2,
      "market_isolated":b<.25,
      "market_mixed":(b>=.25)&(b<.5),
      "market_broad_selloff":b>=.5,
      "last_close_positive":last>0,
      "last_close_nonpositive":last<=0,
      "btc_on":bull[:,None],
      "btc_off":~bull[:,None],
      # Four interpretable, fixed intersections, not an exhaustive search.
      "broad_high_volume":(b>=.5)&(v>=2),
      "isolated_high_volume":(b<.25)&(v>=2),
      "broad_positive_close":(b>=.5)&(last>0),
      "liquid_high_severity":(liq>=20e6)&(z<=-3),
    }
    return {k:events&m for k,m in masks.items()}

def delayed(events,last_day,eligible,quoted,max_wait=3):
    """First positive close within the following 3 decision days, no hindsight."""
    pending=np.zeros(events.shape[1],int);out=np.zeros_like(events)
    for i in range(len(events)):
        # The latest shock is not traded on its own date in this variant.
        hit=(pending>0)&(last_day[i]>0)&eligible[i]&quoted[i]&~events[i]
        out[i]=hit
        pending=np.maximum(0,pending-1)
        pending[hit]=0
        pending[events[i]]=max_wait
    return out

def main():
    started=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    d=protect(make_data(market,{},end),"guard");op=d["open"];close=np.full_like(op,np.nan);volume=close.copy();btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:
                i=d["di"][day];close[i,j]=v[1];volume[i,j]=v[2]
    eligible=d["eligible"].copy();eligible[:,btc]=False
    quoted=np.isfinite(op)&(op>0);bull=gates(close)["asym5_2"][:,btc]
    x=features(close,volume,eligible)
    original,score,_=reversal_candidates(close,btc)["volatility_shock"]
    active=eligible&original&np.isfinite(score)
    np.testing.assert_array_equal(active,eligible&(x["a3"]<=np.log(.95))&(x["shock"]<=-2))
    events=rising(active)&quoted
    subsets=strata(events,x,bull)
    subsets["wait_positive_close"]=delayed(events,x["last_day"],eligible,quoted)
    # Shared same-day/asset controls: ordinary eligible days outside the original shock.
    control=eligible&~active&quoted&np.isfinite(score)&~subsets["wait_positive_close"]
    volbins=np.digitize(d["matrix"][:,FEATURES.index("vol30"),:],[-1/3,1/3])
    dates=np.array(d["dates"]);years=np.array([int(s[:4]) for s in dates]);begin=dates>="2023-05-01"
    cohorts={"all":begin,"2025+":dates>="2025-01-01"}
    for y in range(2023,end.year+1):cohorts[str(y)]=begin&(years==y)
    rows=[]
    stress_cost=(1-.008)*(1-SLIP)/((1+.008)*(1+SLIP))
    for h in HORIZONS:
        ret=forward(op,h);mature=np.arange(len(op))+h<len(op)
        for cohort,p in cohorts.items():
            p=p&mature
            for name,ev in subsets.items():
                r=summarize(ret,ev,control,volbins,years,bull,p,h)
                y=ret[ev&p[:,None]]
                r["fee_stress"]=stats((1+y)*stress_cost/COST-1)
                r["stress_missing_zero"]=stats(np.where(np.isfinite(y),(1+y)*stress_cost/COST-1,-1))
                # Cap the influence of extreme observed winning returns, descriptively.
                r["wins_capped_25pct"]=stats(np.minimum(y,.25))
                rows.append({"signal":name,"ema":"none","horizon":h,"cohort":cohort,**r})
    def get(name,h,cohort):return next(r for r in rows if (r["signal"],r["horizon"],r["cohort"])==(name,h,cohort))
    baseline=get("baseline",3,"2025+")
    assert baseline["observed"]["n"]==3638 and baseline["missing"]==29
    assert abs(baseline["observed"]["mean"]-.6350326373709306)<1e-8,baseline
    def compact(r):
        return {"signal":r["signal"],"h":r["horizon"],"n":r["observed"]["n"],"days":r["days"],"missing":r["missing"],"mean":r["observed"]["mean"],"median":r["observed"]["median"],"win":r["observed"]["win"],"day_weighted":r["day_weighted"]["mean"],"day_delta":r["same_day"]["mean"],"asset_delta":r["same_asset"]["mean"],"stress":r["fee_stress"]["mean"],"missing_stress":r["stress_missing_zero"]["mean"],"capped":r["wins_capped_25pct"]["mean"]}
    for cohort in cohorts:
        rr=[r for r in rows if r["cohort"]==cohort and r["observed"]["n"]>=30 and r["days"]>=10]
        rr.sort(key=lambda r:-r["observed"]["mean"])
        print("SHOCK SUMMARY",cohort,json.dumps({"best":[compact(r) for r in rr[:8]],"baseline3":compact(get("baseline",3,cohort)),"positive":sum(r["observed"]["mean"]>0 for r in rr),"tested":len(rr)}),flush=True)
    # Same subgroup and horizon in both years: avoid promoting an isolated winner.
    stable=[]
    for name in subsets:
        for h in HORIZONS:
            a,b=get(name,h,"2025"),get(name,h,"2026")
            if min(a["observed"]["n"],b["observed"]["n"])>=30 and min(a["days"],b["days"])>=10:
                stable.append({"signal":name,"h":h,"2025":compact(a),"2026":compact(b),"worst_mean":min(a["observed"]["mean"],b["observed"]["mean"])})
    stable.sort(key=lambda r:-r["worst_mean"])
    print("SHOCK STABILITY",json.dumps({"both_positive":sum(r["worst_mean"]>0 for r in stable),"tested":len(stable),"best":stable[:8]}),flush=True)
    save_json(SITE/"shock-diagnostics.json",{"rows":rows,"market":meta,"stability":stable,"methodology":"Original volatility shock: 3-day decline >=5%, at least 2 prior 30-day daily log-return standard deviations scaled sqrt(3). Exact baseline reproduced. Split fresh original events by fixed severity, 30-day pre-shock quote-volume liquidity, shock 3-day volume / pre-shock mean volume, breadth of eligible non-BTC coins down >=5% in 3 days, last close sign, BTC regime, four fixed intersections. Delayed entry uses first observed positive close in next 3 decision days, no same-day entry and no future selection. Controls ordinary inactive eligible days, excluding delayed entries, volatility tercile same day and same asset/year/BTC regime. All inputs lagged before current open, no BTC purchases. Fixed 1/3/7/14/30d exits. Base fee 0.4%, stress 0.8%, slip 0.1% per side. Unknown endpoint counted, stress zero recovery. Wins capped at 25% sensitivity is descriptive not an executable stop. Date-weighting and nonoverlap help assess clustering; no independence assumption. Cohorts overlap; annual grouping entry date. Retrospective subgroup analysis, no holdout."})
    print("SHOCK VERIFIED",len(rows),"cohorts",round(time.monotonic()-started,2),"seconds",flush=True)
if __name__=="__main__":main()
