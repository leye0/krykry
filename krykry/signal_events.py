"""Forward event study, not a portfolio simulation. All entries use prior-close information."""
import json,time
from datetime import date
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market
from .formulas import make_data,FEATURES,save_json
from .defensive import protect
from .trend_combo import gates
from .relative_opportunity import signals,candidates
from .seeds import FEE,SLIP

HORIZONS=(1,3,7,14,30)
COST=(1-FEE)*(1-SLIP)/((1+FEE)*(1+SLIP))

def rising(active):
    result=active.copy();result[0]=False
    result[1:] &= ~active[:-1]
    return result

def forward(open_,h):
    """Fixed-horizon next-open entry/exit. Missing endpoint remains unknown."""
    out=np.full_like(open_,np.nan,dtype=float)
    a,b=open_[:-h],open_[h:]
    valid=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
    out[:-h]=np.divide(b,a,out=np.full_like(a,np.nan),where=valid)*COST-1
    return out

def stats(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return {"n":0,"mean":None,"median":None,"win":None,"p10":None,"p90":None,"avg_win":None,"avg_loss":None}
    win=x[x>0];loss=x[x<0]
    return {"n":len(x),"mean":float(100*x.mean()),"median":float(100*np.median(x)),
            "win":float(100*np.mean(x>0)),"p10":float(100*np.quantile(x,.1)),
            "p90":float(100*np.quantile(x,.9)),
            "avg_win":float(100*win.mean()) if len(win) else None,"avg_loss":float(100*loss.mean()) if len(loss) else None}

def mean_masked(x,mask,axis):
    n=mask.sum(axis=axis)
    return np.divide(np.where(mask,x,0.).sum(axis=axis),n,out=np.full(n.shape,np.nan,dtype=float),where=n>0)

def spaced(t,j,h):
    """Independent per-asset horizon windows; still cross-asset dependence."""
    last={};keep=[]
    for k,(i,a) in enumerate(zip(t,j)):
        if i>=last.get(a,-h)+h:
            keep.append(k);last[a]=i
    return np.array(keep,dtype=int)

def summarize(ret,events,control,volbins,years,bull,period,h):
    # A signal is observed on any executable entry day, but the endpoint must
    # fall inside the dataset. Unknown endpoints are counted, not silently dropped.
    t,j=np.where(events&period[:,None])
    if not len(t):
        return {"events":0,"assets":0,"days":0,"missing":0,"observed":stats([]),"missing_zero_sensitivity":stats([]),"same_day":stats([]),"same_asset":stats([]),"day_weighted":stats([]),"nonoverlap":stats([])}
    y=ret[t,j];ok=np.isfinite(y)
    daybase=np.full(ret.shape,np.nan);assetbase=np.full(ret.shape,np.nan)
    valid=control&np.isfinite(ret)&period[:,None]
    for b in (0,1,2):
        m=valid&(volbins==b);v=mean_masked(ret,m,1)
        daybase=np.where(volbins==b,v[:,None],daybase)
    # Same asset, same calendar year, same BTC regime, ordinary (inactive) days.
    for yr in np.unique(years[period]):
        for state in (False,True):
            idx=(years==yr)&(bull==state)&period
            if not idx.any():continue
            v=mean_masked(ret[idx],valid[idx],0);assetbase[idx]=v
    day=daybase[t,j];asset=assetbase[t,j]
    d=np.unique(t[ok])
    daymeans=[y[ok&(t==k)].mean() for k in d]
    k=spaced(t,j,h)
    return {"events":len(t),"assets":len(np.unique(j)),"days":len(np.unique(t)),"missing":int((~ok).sum()),
            "observed":stats(y),"missing_zero_sensitivity":stats(np.where(ok,y,-1.)),
            "same_day":stats(y-day),"same_asset":stats(y-asset),
            "day_control":stats(day[ok&np.isfinite(day)]),"asset_control":stats(asset[ok&np.isfinite(asset)]),
            "day_weighted":stats(daymeans),"nonoverlap":stats(y[k])}

def main():
    start=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    d=protect(make_data(market,{},end),"guard");op=d["open"];close=np.full_like(op,np.nan);btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:close[d["di"][day],j]=v[1]
    eligible=d["eligible"].copy();eligible[:,btc]=False
    quoted=np.isfinite(op)&(op>0);gs=gates(close);bull=gs["asym5_2"][:,btc]
    z=signals(close,btc);cs=candidates(z)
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
    result={"rows":rows,"market":meta,"methodology":"Event study only; BTC never an entry. A new event is the false-to-true transition of eligibility + signal + optional EMA gate, executable at current open after prior close; no initial artificial event. Horizons 1/3/7/14/30 calendar days, net round-trip fee 40bps and slippage 10bps each side. No stop or portfolio constraint. Missing exit quote is unknown, counted separately, plus a zero-recovery (-100%) sensitivity, not a verified realized loss. End-of-data incomplete horizons excluded. Same-day controls: inactive eligible coins in the same EMA gate and prior volatility tercile, mean return on that date; same-asset controls: inactive eligible days in same calendar year and BTC EMA regime within cohort. Both control differences in percentage points, conditional on observed endpoints. Not randomized or causal. Nonoverlap per asset, not across assets. Equal-date means reduce clustering. Annual cohort based on entry date, exits can cross year. All history previously explored; no out-of-sample significance claim."}
    save_json(SITE/"signal-events.json",result)
    for cohort in ("all","2025+","2025+_btc_off"):
        rr=[r for r in rows if r["cohort"]==cohort and r["observed"]["n"]>=30]
        rr.sort(key=lambda r:-(r["observed"]["median"]))
        print("EVENT SUMMARY",cohort,json.dumps({"best":[{"signal":r["signal"],"ema":r["ema"],"h":r["horizon"],"n":r["observed"]["n"],"missing":r["missing"],"mean":r["observed"]["mean"],"median":r["observed"]["median"],"win":r["observed"]["win"],"day_delta":r["same_day"]["mean"],"asset_delta":r["same_asset"]["mean"],"day_weighted":r["day_weighted"]["mean"],"nonoverlap":r["nonoverlap"]["median"]} for r in rr[:8]],"positive_median":sum(r["observed"]["median"]>0 for r in rr),"tested":len(rr)}),flush=True)
    print("EVENT VERIFIED",len(rows),"event cohorts",round(time.monotonic()-start,2),"seconds",flush=True)
if __name__=="__main__":main()
