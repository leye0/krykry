"""Mirror the previous forward study with fixed mean-reversion hypotheses."""
import json,time
from datetime import date
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market
from .formulas import make_data,FEATURES,save_json,lag,roll
from .defensive import protect
from .trend_combo import gates
from .relative_opportunity import signals
from .signal_events import HORIZONS,rising,forward,summarize

def reversal_candidates(close,btc):
    z=signals(close,btc)
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(np.where(close>0,close,np.nan))
        r=lc-lag(lc,1)
        a1=lag(r,1);a3=lag(roll(r,3)*3,1);a7=lag(roll(r,7)*7,1)
        a30=z["a30"];a14=z["a14"]
        rel14=z["rel14"];res14=z["res14"];rel30=z["rel30"]
        # Prior 30-day volatility before the three-day shock window.
        vol=lag(np.sqrt(np.maximum(0,roll(r*r,30)-roll(r,30)**2)),4)
        shock=np.divide(a3,vol*np.sqrt(3),out=np.full_like(a3,np.nan),where=vol>1e-8)
        # Yesterday's positive close follows a decline already observed the day before.
        prev7=lag(a7,1)
        prior30=lag(a30,3)
        p=lambda x:np.log1p(x)
        def row(entry,score):return entry,score,score
        return {
          "drop1_5":row(a1<=p(-.05),a1),
          "drop3_10":row(a3<=p(-.10),a3),
          "drop14_10":row(a14<=p(-.10),a14),
          "relative14_inverse":row((a14<=p(-.05))&(rel14<=p(-.10)),rel14),
          "relative30_inverse":row((a30<=p(-.10))&(rel30<=p(-.15)),rel30),
          "residual14_inverse":row((a14<=p(-.05))&(res14<=p(-.10)),res14),
          "decorr14_inverse":row((a14<=p(-.05))&(rel14<=p(-.10))&(z["past_corr"]>=.5)&(z["drop"]>=.3),rel14),
          "decorr_strict_inverse":row((a14<=p(-.10))&(rel14<=p(-.15))&(z["past_corr"]>=.5)&(z["recent_corr"]<=.3)&(z["drop"]>=.3),rel14),
          "volatility_shock":row((a3<=p(-.05))&(shock<=-2),shock),
          "pullback_uptrend":row((prior30>=p(.10))&(a3<=p(-.05)),a3),
          "rebound_after_drop":row((prev7<=p(-.10))&(a1>=p(.02)),a1),
        }

def main():
    start=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    d=protect(make_data(market,{},end),"guard");op=d["open"];close=np.full_like(op,np.nan);btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:close[d["di"][day],j]=v[1]
    eligible=d["eligible"].copy();eligible[:,btc]=False
    quoted=np.isfinite(op)&(op>0);gs=gates(close);bull=gs["asym5_2"][:,btc]
    cs=reversal_candidates(close,btc)
    # Prior cross-sectional volatility rank bins; avoid comparing a volatile
    # signal coin with a low-volatility control merely because both trade today.
    vol=d["matrix"][:,FEATURES.index("vol30"),:]
    bins=np.digitize(vol,[-1/3,1/3])
    dates=np.array(d["dates"]);years=np.array([int(x[:4]) for x in dates])
    begin=dates>="2023-05-01";rows=[]
    for h in HORIZONS:
        ret=forward(op,h);mature=np.arange(len(op))+h<len(op)
        cohorts={"all":begin,"2025+":dates>="2025-01-01","btc_on":begin&bull,"btc_off":begin&~bull,
                 "2025+_btc_on":(dates>="2025-01-01")&bull,"2025+_btc_off":(dates>="2025-01-01")&~bull}
        for y in range(2023,end.year+1):cohorts[str(y)]=begin&(years==y)
        for name,(entry,score,_) in cs.items():
            for local in ("none","ema5","ema20"):
                gate=np.ones_like(eligible) if local=="none" else gs[local]
                active=eligible&entry&gate&np.isfinite(score)
                events=rising(active)&quoted
                # Same entry eligibility and EMA gate, but not currently signaling.
                control=eligible&gate&~active&quoted&np.isfinite(score)
                for cohort,period in cohorts.items():
                    p=period&mature
                    r=summarize(ret,events,control,bins,years,bull,p,h)
                    rows.append({"signal":name,"ema":local,"horizon":h,"cohort":cohort,**r})
    result={"rows":rows,"market":meta,"methodology":"Mean-reversion event study only; fixed thresholds, no fitting; BTC never an entry. A new event is the false-to-true transition of eligibility + signal + optional EMA gate, executable at current open after prior close; no initial artificial event. Horizons 1/3/7/14/30 calendar days, net round-trip fee 40bps and slippage 10bps each side. No stop or portfolio constraint. Missing exit quote is unknown, counted separately, plus a zero-recovery (-100%) sensitivity, not a verified realized loss. End-of-data incomplete horizons excluded. Same-day controls: inactive eligible coins in the same EMA gate and prior volatility tercile, mean return on that date; same-asset controls: inactive eligible days in same calendar year and BTC EMA regime within cohort. Both control differences in percentage points, conditional on observed endpoints. Not randomized or causal. Nonoverlap per asset, not across assets. Equal-date means reduce clustering. Annual cohort based on entry date, exits can cross year. All history previously explored; no out-of-sample significance claim."}
    save_json(SITE/"reversal-events.json",result)
    for cohort in ("all","2023","2024","2025","2026","2025+","2025+_btc_off","2025+_btc_on"):
        rr=[r for r in rows if r["cohort"]==cohort and r["observed"]["n"]>=30]
        rr.sort(key=lambda r:-(r["observed"]["mean"]))
        print("REVERSAL SUMMARY",cohort,json.dumps({"best":[{"signal":r["signal"],"ema":r["ema"],"h":r["horizon"],"n":r["observed"]["n"],"missing":r["missing"],"mean":r["observed"]["mean"],"median":r["observed"]["median"],"win":r["observed"]["win"],"day_delta":r["same_day"]["mean"],"asset_delta":r["same_asset"]["mean"],"day_weighted":r["day_weighted"]["mean"],"nonoverlap":r["nonoverlap"]["median"]} for r in rr[:5]],"positive_median":sum(r["observed"]["median"]>0 for r in rr),"positive_mean":sum(r["observed"]["mean"]>0 for r in rr),"positive_both":sum(r["observed"]["mean"]>0 and r["observed"]["median"]>0 for r in rr),"positive_controls":sum(r["observed"]["mean"]>0 and (r["same_day"]["mean"] or -999)>0 and (r["same_asset"]["mean"] or -999)>0 for r in rr),"tested":len(rr)}),flush=True)
    print("REVERSAL VERIFIED",len(rows),"event cohorts",round(time.monotonic()-start,2),"seconds",flush=True)
if __name__=="__main__":main()
