"""Distinguish common market shocks from asset-specific residual shocks."""
import json,time,warnings
from datetime import date
import numpy as np
from .settings import DATA,SITE
from .early_hybrid import load as load_early
from .multiyear import merge_market
from .formulas import make_data,save_json,lag,roll
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising,forward,stats
from .crisis_cycles import measures,classify
from .crisis_light import policies,capped_engine
from .shock_hybrid import run
from .hybrid_rolling import compact,metrics,summarize,paired
from .seeds import FEE

NAMES=("btc_hold","btc_ema","dynamic","context_exit","cluster_cap","residual_rank","relative_veto","relative_cap")

def relative_shock(close,eligible,btc):
    """All estimates exclude the observed 3-day shock; decision uses prior close."""
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(np.where(close>0,close,np.nan));r=lc-lag(lc,1)
        e=eligible.copy();e[:,btc]=False
        valid=e&np.isfinite(r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            med=np.nanmedian(np.where(valid,r,np.nan),axis=1)
        med[valid.sum(axis=1)<10]=np.nan
        m=np.where(np.isfinite(r),med[:,None],np.nan)
        ar=roll(r,60);am=roll(m,60)
        vr=np.maximum(0,roll(r*r,60)-ar*ar)
        vm=np.maximum(0,roll(m*m,60)-am*am)
        cov=roll(r*m,60)-ar*am
        beta=np.clip(np.divide(cov,vm,out=np.full_like(cov,np.nan),where=vm>1e-12),0,3)
        intercept=ar-beta*am
        sigma=np.sqrt(np.maximum(0,vr+beta*beta*vm-2*beta*cov))
        beta,intercept,sigma=lag(beta,4),lag(intercept,4),lag(sigma,4)
        a=lag(roll(r,3)*3,1);market=lag(roll(m,3)*3,1)
        residual=a-(3*intercept+beta*market)
        z=np.divide(residual,sigma*np.sqrt(3),out=np.full_like(a,np.nan),where=sigma>1e-8)
        share=np.divide(-residual,-a,out=np.full_like(a,np.nan),where=a<0)
    return z,share

def is_relative(z,share):return (z<=-2)&(share>=.5)

def clusters(signal,eligible,a3):
    valid=eligible&np.isfinite(a3)
    n=valid.sum(axis=1)
    count=signal.sum(axis=1)
    frac=count/np.maximum(n,1)
    breadth=(valid&(a3<=np.log(.95))).sum(axis=1)/np.maximum(n,1)
    return count,frac,breadth

def variants(events,score,z,share,count,frac,broad,tier,light,op,forced,btc):
    n=len(op);large=(count>=5)&(broad>=.5);medium=(count>=3)&(broad>=.25)
    cap=np.where(large,.3,np.where(medium,.5,1.))
    relative=is_relative(z,share)
    # Unknown residuals are not classified as safe; retain outside broad clusters.
    veto=events&(~large[:,None]|relative)
    rank=np.where(np.isfinite(z),-z,-1e6)
    # Keep original ordering outside a cluster.
    rank=np.where(medium[:,None],rank,score)
    def pack(ev,sc,cp=None,fo=forced):
        return compact(op,ev,sc,fo,btc),cp
    return {"dynamic":pack(events,score),"btc_hold":pack(events,score),"btc_ema":pack(events,score),
            "context_exit":pack(events,score,light["context_cap"],forced|light["emergency"][:,None]),
            "cluster_cap":pack(events,score,cap),
            "residual_rank":pack(events,rank,cap),
            "relative_veto":pack(veto,score),
            "relative_cap":pack(veto,rank,cap)}

def execute(p,gate,i,j,name,fee=FEE):
    args,cap=p[name]
    if name in ("btc_hold","btc_ema","dynamic"):return run(*args,gate,i,j,name,fee=fee)
    return capped_engine(*args,gate,i,j,fee=fee,alt_cap=cap)

def diagnose(events,z,share,count,frac,broad,op,dates):
    relative=is_relative(z,share);known=np.isfinite(z)&np.isfinite(share)
    groups={"all":events,"isolated":events&(count[:,None]<=2),"cluster":events&((count>=5)&(broad>=.5))[:,None],
            "relative":events&relative,"common":events&known&~relative,"unknown":events&~known,
            "cluster_relative":events&relative&((count>=5)&(broad>=.5))[:,None],
            "cluster_common":events&known&~relative&((count>=5)&(broad>=.5))[:,None]}
    result={}
    for cohort in ("all","2020-22","2023-26","2025-26"):
        d=np.array(dates);period=np.ones(len(d),bool) if cohort=="all" else d<"2023-01-01" if cohort=="2020-22" else d>="2023-01-01" if cohort=="2023-26" else d>="2025-01-01"
        result[cohort]={}
        for name,mask in groups.items():
            t,j=np.where(mask&period[:,None]&(np.arange(len(d))+3<len(d))[:,None])
            r=forward(op,3)[t,j];good=np.isfinite(r);days=np.unique(t[good])
            result[cohort][name]={"n":len(r),"days":len(np.unique(t)),"missing":int((~good).sum()),"observed":stats(r),"zero_recovery":stats(np.where(good,r,-1.)),"day_weighted":stats([r[good&(t==i)].mean() for i in days])}
    return result

def main():
    t=time.monotonic();market,sources=load_early(DATA);new,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    for s,bars in new.items():
        dest=market.setdefault(s,{})
        if dest.keys()&bars.keys():raise ValueError("overlap")
        dest.update(bars)
    assert sum(len(v) for v in market.values())==248517+meta["bars"]
    d=protect(make_data(market,{},end,first=date(2020,1,1)),"guard")
    op=d["open"];close=np.full_like(op,np.nan);volume=close.copy();forced=np.zeros(op.shape,bool);btc=d["btc"];dates=d["dates"];last=len(dates)-1
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            i=d["di"][day];close[i,j]=v[1];volume[i,j]=v[2]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    e=d["eligible"].copy();e[:,btc]=False;x=features(close,volume,e)
    active=e&(x["a3"]<=np.log(.95))&(x["shock"]<=-2)
    signal=rising(active)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    events=signal&np.isfinite(op)&(op>0)
    first=d["di"]["2020-03-07"];events[:first]=False;signal[:first]=False
    gate=gates(close)["asym5_2"][:,btc]
    z,drop,breadth,recovery,_=measures(close,d["eligible"],btc)
    tier=classify(z,drop,breadth)["any"]
    start_guard=d["di"]["2020-05-01"];tier[:start_guard]=0
    bc=close[:,btc:btc+1];bull=lag(bc,1)[:,0]>lag(roll(bc,120),1)[:,0]
    light=policies(tier,bull,recovery,start_guard)
    residual,share=relative_shock(close,e,btc)
    # The signal count includes unquoted assets; current opening price can
    # only affect execution feasibility, never the risk classification.
    count,frac,broad=clusters(signal,e,x["a3"])
    p=variants(events,-x["shock"],residual,share,count,frac,broad,tier,light,op,forced,btc)
    baseline=run(*p["dynamic"][0],gate,first,last,"dynamic")
    assert abs(baseline["curve"][-1]-14862.453480131544)<1e-5
    # Independent event study: all opportunities, not only portfolio purchases.
    study=diagnose(events,residual,share,count,frac,broad,op,dates)
    print("CONTAGION EVENTS",json.dumps(study),flush=True)
    np.testing.assert_allclose(baseline["curve"],capped_engine(*p["dynamic"][0],gate,first,last,alt_cap=np.ones(len(op)))["curve"],rtol=1e-12,atol=1e-8)
    ranges=[("all",first,last),("2020-22",first,d["di"]["2022-12-31"]),("2023-26",d["di"]["2023-01-01"],last)]
    for y in range(2020,2027):ranges.append((str(y),max(first,d["di"][str(y)+"-01-01"]),d["di"][str(y+1)+"-01-01"] if y<2026 else last))
    periods=[]
    for label,i,j in ranges:
        rows=[]
        for name in NAMES:
            r=execute(p,gate,i,j,name)
            stress=execute(p,gate,i,j,name,.008)
            cv=r.pop("curve");w=r.pop("weights");r.pop("log")
            final,dd=metrics(cv)
            r.update(name=name,final=final,dd=dd,stress=float(stress["curve"][-1]),btc_weight=float(w[:,0].mean()),alt_weight=float(w[:,1].mean()),curve=cv.tolist())
            rows.append(r)
        periods.append({"label":label,"start":dates[i],"end":dates[j],"rows":rows})
        print("CONTAGION PORTFOLIO",label,json.dumps([{k:v for k,v in r.items() if k!="curve"} for r in rows]),flush=True)
    # Same 90/365-day start windows as prior overlay, plus clean era cohorts.
    horizons=[];names=tuple(n for n in NAMES if n!="btc_hold")
    for h in (90,365):
        windows=[]
        for i in range(first,last-h+1,7 if h==90 else 1):
            vals={name:metrics(execute(p,gate,i,i+h,name)["curve"]) for name in names}
            windows.append({"start":dates[i],"end":dates[i+h],"values":{k:list(v) for k,v in vals.items()}})
        cohorts={}
        for label in ("all","2020-22","2023-26"):
            rr=[r for r in windows if label=="all" or (r["end"]<"2023-01-01" if label=="2020-22" else r["start"]>="2023-01-01")]
            vals={k:[r["values"][k] for r in rr] for k in names}
            cohorts[label]={"n":len(rr),"stats":{k:summarize(v) for k,v in vals.items()},"pairs":{k:paired(vals[k],vals["dynamic"]) for k in names if k!="dynamic"}}
            print("CONTAGION ROLLING",h,label,json.dumps(cohorts[label]),flush=True)
        horizons.append({"horizon":h,"cohorts":cohorts,"windows":windows})
    counts={"cluster_days":int((count>=5).sum()),"broad_cluster_days":int(((count>=5)&(broad>=.5)).sum()),"events":int(events.sum()),"relative_events":int((events&is_relative(residual,share)).sum())}
    print("CONTAGION DAYS",json.dumps(counts),flush=True)
    save_json(SITE/"contagion.json",{"periods":periods,"horizons":horizons,"days":counts,"event_study":study,"sources":sources+meta["sources"],"methodology":"Frozen 2020-2026 data, continuous baseline verified. Original BTC gate, costs, event signal and exits retained. Signal cluster uses count >=5 and breadth >=50% of eligible assets with 3-day loss >=5%;; fraction denominator all eligible with valid 3-day return. Moderate concentration cap 50% for >=3 signals and breadth >=25%; broad cluster cap 30% for >=5 and breadth >=50%. Relative shock measured against equal-weight market median daily log return: 60-day pre-shock regression beta clipped 0..3; residual standardized by pre-shock residual volatility, threshold <=-2 plus >=50% of observed negative shock unexplained by market. Variants isolate concentration only, residual ranking, and targeted veto of common-factor shocks during broad clusters. Context_exit comparator retained. No BTC intervention except original EMA. 3-day exit and execution rules unchanged, no provider downloads. Missing endpoints counted and zero recovery sensitivity. Annual reset and continuous results, 90d weekly samples, 365d every daily start. Era cohorts exclude cross-boundary windows. Retrospective, overlapping data, not independent validation; incomplete delisting ledger, no news."})
    print("CONTAGION VERIFIED",len(periods)*len(NAMES),"comparisons",sum(len(r["windows"]) for r in horizons),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
