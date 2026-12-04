"""Multiscale market shock and recovery event study; no portfolio refitting."""
import json,time
from datetime import date
from functools import lru_cache
import numpy as np
from .settings import DATA,SITE
from .early_hybrid import load as load_early
from .multiyear import merge_market
from .formulas import make_data,lag,roll,save_json
from .defensive import protect
from .signal_events import stats
from .seeds import FEE,SLIP

SCALES=(1,3,7,14,30)
HORIZONS=(1,3,7,14,30,60,90)
LEVELS=(("mini",1.5,.02),("moderate",2.5,.05),("severe",3.5,.10))
WAIT=30
METHODS=("immediate","positive_day","positive3","stable_breadth","cooling_vol","btc_confirm")

def mean_mask(x,mask):
    n=mask.sum(axis=1)
    return np.divide(np.where(mask,x,0.).sum(axis=1),n,out=np.full(len(x),np.nan),where=n>0)

def measures(close,eligible,btc):
    """Decision row i uses closes through i-1 only. No current open in signals."""
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(np.where(close>0,close,np.nan));r=lc-lag(lc,1)
        e=eligible.copy();e[:,btc]=False
        # Eligibility for a day's close-to-close return was known before that day.
        good=e&np.isfinite(r);coverage=good.sum(axis=1)/np.maximum(1,e.sum(axis=1))
        market=mean_mask(r,good)
        market[(good.sum(axis=1)<10)|(coverage<.9)]=np.nan
        m=market[:,None];br=r[:,btc:btc+1]
        z={};drop={};breadth={}
        for h in SCALES:
            a=lag(roll(m,h)*h,1)[:,0]
            # Volatility reference ends before the measured h-day shock.
            sigma=lag(np.sqrt(np.maximum(0,roll(m*m,60)-roll(m,60)**2)),h+1)[:,0]
            z[h]=np.divide(-a,sigma*np.sqrt(h),out=np.full_like(a,np.nan),where=sigma>1e-8)
            drop[h]=1-np.exp(a)
            b=lag(roll(r,h)*h,1);ok=e&np.isfinite(b)
            breadth[h]=mean_mask((b<0).astype(float),ok)
        m1=lag(m,1)[:,0];m3=lag(roll(m,3)*3,1)[:,0]
        btc3=lag(roll(br,3)*3,1)[:,0]
        short=lag(np.sqrt(np.maximum(0,roll(m*m,7)-roll(m,7)**2)),1)[:,0]
        old=lag(np.sqrt(np.maximum(0,roll(m*m,7)-roll(m,7)**2)),8)[:,0]
        # A geometric market indicator, not an executable investment return.
        index=np.cumsum(np.nan_to_num(market,nan=0.))
        idx=lag(index[:,None],1)[:,0]
        no_low=np.zeros(len(market),bool)
        for i in range(6,len(market)):
            # Three latest closes all above the minimum of preceding 3.
            no_low[i]=np.isfinite(market[i-6:i]).all() and min(idx[i-2:i+1])>min(idx[i-5:i-2])
        recovery={"positive_day":m1>0,"positive3":m3>0,"stable_breadth":no_low&(breadth[3]<.5),"cooling_vol":(m3>0)&(short<old),"btc_confirm":(m3>0)&(btc3>0)&(breadth[3]<.5)}
    return z,drop,breadth,recovery,coverage

def classify(z,drop,breadth):
    out={}
    for h in SCALES:
        tier=np.zeros(len(z[h]),int)
        for k,(_,sigma,loss) in enumerate(LEVELS,1):
            tier[(z[h]>=sigma)&(drop[h]>=loss)&(breadth[h]>=.6)]=k
        out[h]=tier
    out["any"]=np.max(np.stack(list(out.values())),axis=0)
    return out

def episodes(tier,first):
    """One fresh episode until three quiet days; escalation is a separate
    observable milestone, never assign the future maximum to the initial day."""
    out=[];seen=0;quiet=3;episode=-1
    for i in range(first,len(tier)):
        k=int(tier[i])
        if k==0:
            quiet+=1
            if quiet>=3:seen=0
            continue
        quiet=0
        if seen==0:episode=i
        if k>seen:
            out.append((i,k,episode));seen=k
    return out

def entry_date(i,mask,last):
    js=np.flatnonzero(mask[i+1:min(last+1,i+WAIT+1)])
    return i+1+int(js[0]) if len(js) else None

def outcome(op,ids,i,h,fee=FEE):
    """Executable fixed equal-cash basket, missing endpoint = zero lower bound.
    Stale marks up to 3 days; afterwards zero. Entry quote filter only."""
    ids=np.asarray(ids,int)
    if not len(ids):return None
    px=op[i:i+h+1,ids];quoted=np.isfinite(px)&(px>0)
    if not quoted[0].all():raise ValueError("unquoted entry")
    last=px[0].copy();stale=np.zeros(len(ids),int);curve=[]
    entry=1/((1+fee)*(1+SLIP))
    for row,ok in zip(px,quoted):
        last[ok]=row[ok];stale[ok]=0;stale[~ok]+=1
        curve.append(float(np.mean(np.where(stale<=3,last/px[0],0.))*entry))
    end=np.where(quoted[-1],px[-1]/px[0],0.)
    net=float(end.mean()*entry*(1-fee)*(1-SLIP)-1)
    # Terminal missing values penalized even if last quote was recent.
    trough=min(min(curve)-1,net)
    return {"return":net,"trough":trough,"missing":int((~quoted[-1]).sum()),"assets":len(ids)}

def summary(rows):
    if not rows:return {"n":0,"return":stats([]),"recovery_wait":None,"relapse5":None,"relapse10":None,"relapse20":None,"missing":0}
    r=np.array([x["return"] for x in rows]);v=np.array([x["trough"] for x in rows])
    return {"n":len(rows),"return":stats(r),"recovery_wait":float(np.median([x["wait"] for x in rows])),"relapse5":float(100*np.mean(v<=-.05)),"relapse10":float(100*np.mean(v<=-.10)),"relapse20":float(100*np.mean(v<=-.20)),"missing":sum(x["missing"] for x in rows),"median_trough":float(100*np.median(v))}

def main():
    t=time.monotonic();market,sources=load_early(DATA);new,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    for s,bars in new.items():
        dest=market.setdefault(s,{})
        if dest.keys()&bars.keys():raise ValueError("overlap")
        dest.update(bars)
    assert sum(len(v) for v in market.values())==248517+meta["bars"]
    d=protect(make_data(market,{},end,first=date(2020,1,1)),"guard")
    op=d["open"];close=np.full_like(op,np.nan);btc=d["btc"];dates=d["dates"];last=len(dates)-1
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():close[d["di"][day],j]=v[1]
    z,drop,breadth,recovery,coverage=measures(close,d["eligible"],btc)
    tiers=classify(z,drop,breadth);first=d["di"]["2020-05-01"]
    liquid=d["eligible"]&(d["liquidity"]>=20e6)&np.isfinite(op)&(op>0);liquid[:,btc]=False
    @lru_cache(maxsize=None)
    def get(i,h,asset):
        ids=[btc] if asset=="btc" else np.flatnonzero(liquid[i])
        return outcome(op,ids,i,h)
    records=[];rows=[]
    for scale,tier in tiers.items():
        es=episodes(tier,first)
        for i,k,ep in es:
            entries={"immediate":i,**{name:entry_date(i,mask,last) for name,mask in recovery.items()}}
            records.append({"scale":str(scale),"level":LEVELS[k-1][0],"date":dates[i],"episode":dates[ep],"entries":{key:dates[j] if j is not None else None for key,j in entries.items()}})
            for name,j in entries.items():
                if j is None:continue
                for h in HORIZONS:
                    if j+h>last:continue
                    for asset in ("btc","liquid_basket"):
                        a=get(j,h,asset)
                        if a is not None:rows.append({"scale":str(scale),"level":LEVELS[k-1][0],"date":dates[i],"episode":dates[ep],"entry":dates[j],"method":name,"h":h,"asset":asset,"wait":j-i,**a})
    # Matching immediate comparator restricted to the exact milestones that
    # had a given recovery signal and a complete outcome. Report missed signals.
    from collections import defaultdict
    buckets=defaultdict(list)
    for r in rows:buckets[(r['scale'],r['level'],r['method'],r['h'],r['asset'])].append(r)
    groups=[];index={(r["scale"],r["level"],r["date"],r["h"],r["asset"]):r for r in rows if r["method"]=="immediate"}
    for scale in map(str,tiers):
        for level,_,_ in LEVELS:
            for cohort in ("all","2020-22","2023-26"):
                ok=lambda d:cohort=="all" or (d<"2023-01-01" if cohort=="2020-22" else d>="2023-01-01")
                base=[r for r in records if r["scale"]==scale and r["level"]==level and ok(r["date"])]
                for method in METHODS:
                    for h in HORIZONS:
                        # Same follow-up opportunity: each starting milestone
                        # has 30 days to recover plus the full return horizon.
                        mature=[r for r in base if d["di"][r["date"]]+(WAIT if method!="immediate" else 0)+h<=last]
                        keys={r["date"] for r in mature}
                        for asset in ("btc","liquid_basket"):
                            rr=[r for r in buckets[(scale,level,method,h,asset)] if r["date"] in keys]
                            pairs=[(r,index[(scale,level,r["date"],h,asset)]) for r in rr if (scale,level,r["date"],h,asset) in index]
                            groups.append({"scale":scale,"level":level,"cohort":cohort,"method":method,"h":h,"asset":asset,"eligible_milestones":len(mature),"distinct_episodes":len(set(r["episode"] for r in rr)),"no_recovery":sum(r["entries"][method] is None for r in mature),"stats":summary(rr),"paired_immediate":summary([q for _,q in pairs]),"paired_delta":stats([r["return"]-q["return"] for r,q in pairs])})
    for cohort in ("all","2020-22","2023-26"):
        g=[r for r in groups if r["scale"]=="any" and r["cohort"]==cohort and r["asset"]=="btc" and r["h"] in (7,30,90)]
        print("CRISIS SUMMARY",cohort,json.dumps([{"level":r["level"],"h":r["h"],"method":r["method"],"n":r["stats"]["n"],"episodes":r["distinct_episodes"],"median":r["stats"]["return"]["median"],"win":r["stats"]["return"]["win"],"relapse10":r["stats"]["relapse10"],"wait":r["stats"]["recovery_wait"],"delta":r["paired_delta"]["median"]} for r in g]),flush=True)
    print("CRISIS COUNTS",json.dumps({str(k):{name:sum(1 for r in records if r["scale"]==str(k) and r["level"]==name) for name,_,_ in LEVELS} for k in tiers}),flush=True)
    save_json(SITE/"crisis-cycles.json",{"groups":groups,"events":records,"outcomes":rows,"sources":sources+meta["sources"],"methodology":"2020-05-01 to 2026-12-02, prior close only. Market geometric log-return proxy from prior-day eligible nonBTC assets, minimum 10, >=90% observed; no current quote in signal. 1/3/7/14/30 day decline normalized by preceding 60 daily market returns excluding shock; 60% negative breadth. Severity levels 1.5/2.5/3.5 sigma and >=2/5/10% decline. Per-scale or max across scales; new milestone on escalation, episode reset after 3 quiet days; scales and milestones overlap. First recovery condition within next 30 days: positive day, positive 3d, no new low + majority up, declining 7d volatility + positive 3d, BTC and market positive 3d + majority up. No future maximum used in entry. Outcomes next open to open 1/3/7/14/30/60/90d, BTC or fixed equal-cash liquid basket (prior 30d >=20M), fee 0.4% + slip 0.1% each side. Missing endpoint zero recovery; stale marks <=3 days then zero. Relapse = drawdown below entry including costs, not peak-to-trough. Waiting outcomes conditional on recovery; report absent signals, paired immediate on same milestones but different exit dates. No thresholds optimized; descriptive historical research, no independent observations assumed. Incomplete delisting ledger and no news use. Original hybrid unchanged."})
    print("CRISIS VERIFIED",len(records),"milestones",len(rows),"outcomes",len(groups),"groups",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
