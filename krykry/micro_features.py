"""Minute-level paper research: causal vote proxies and delayed open-to-open labels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .micro_fast import MaskAudit

DAY=1440
HORIZONS=(1,2,5,10,15,30,60,120,240)
COSTS=(9,19,39,60)  # hypothetical round-trip bps, not verified venue fills
IDS=(2,6,7,8,9,10,11,12)
CAL=7*DAY
SPLIT=20*DAY
LOCK=25*DAY
DELAY=2  # bar t closes at t+1; one additional minute to entry
MIN_QUOTE_15M=15000
VERSION="minute-v1"


def shift(a,k):
    a=np.asarray(a,dtype=float)
    out=np.full(a.shape,np.nan)
    if k==0: return a.copy()
    if k<len(a): out[k:]=a[:-k]
    return out


def rolling(a,k):
    a=np.asarray(a,dtype=float)
    finite=np.isfinite(a)
    s=np.r_[0.,np.cumsum(np.where(finite,a,0.))]
    n=np.r_[0,np.cumsum(finite)]
    out=np.full(a.shape,np.nan)
    if k<=len(a):
        out[k-1:]=np.where(n[k:]-n[:-k]==k,s[k:]-s[:-k],np.nan)
    return out


def mean(a,k):
    return rolling(a,k)/k


def ret(c,k):
    with np.errstate(divide="ignore",invalid="ignore"):
        return np.log(c/shift(c,k))*10000


def mask_votes(x, btc, basket, spot=None):
    """Each row is available only after its minute closes. No label used except
    M06 fixed calibration from completed days 0–6, unavailable before day 7."""
    n=len(x)
    c=x[:,3]; r=ret(c,1); r5=ret(c,5); r15=ret(c,15)
    vol=np.sqrt(mean(r*r,60))
    b5=ret(btc,5)
    # Bitcoin propagation, distinct from broad leave-one-out basket reversion.
    lag=b5-r5
    s2=np.where(np.isfinite(lag+vol),
                np.where((np.abs(b5)>np.maximum(12,2*vol))&(np.sign(b5)*lag>np.maximum(8,vol)),np.sign(b5),0),np.nan)
    # Hour-of-day conditional mean of delayed 5m returns on calibration only.
    s6=np.full(n,np.nan)
    if n>CAL:
        y=forward(x,5,CAL)
        for h in range(24):
            hours=(np.arange(CAL)//60)%24==h
            vals=y[:CAL][hours]; vals=vals[np.isfinite(vals)]
            m=vals.mean() if len(vals)>=100 else np.nan
            idx=np.arange(CAL,n)
            s6[idx[(idx//60)%24==h]]=np.sign(m) if np.isfinite(m) and abs(m)>=2 else (0 if np.isfinite(m) else np.nan)
    s7=np.full(n,np.nan)
    if spot is not None:
        basis=np.log(c/spot)*10000
        dev=basis-mean(basis,60)
        s7=np.where(np.isfinite(dev),np.where(abs(dev)>=10,-np.sign(dev),0),np.nan)
    # Signed aggressive quote flow; this is not L2 book imbalance.
    q=x[:,5]; buy=x[:,8]
    q5=rolling(q,5)
    with np.errstate(divide="ignore",invalid="ignore"):
        flow=(2*rolling(buy,5)-q5)/q5
        last=(2*buy-q)/q
    old=shift(flow,1)
    s8=np.where(np.isfinite(old+last+r5),np.where((old<-.35)&(last>.15)&(r5<-10),1,
           np.where((old>.35)&(last<-.15)&(r5>10),-1,0)),np.nan)
    # Volatility compression and breakout: compare with prior ranges only.
    short=np.sqrt(mean(r*r,5)); prior=shift(np.sqrt(mean(r*r,60)),1)
    comp=shift(short,1)<.65*prior
    s9=np.where(np.isfinite(shift(short,1)+prior+r),
                np.where(comp&(abs(r)>np.maximum(8,1.5*prior)),np.sign(r),0),np.nan)
    # Trade-volume VWAP from base/quote volume, not OHLC approximation.
    with np.errstate(divide="ignore",invalid="ignore"):
        vwap=rolling(q,15)/rolling(x[:,4],15)
        dev=np.log(c/vwap)*10000
    s10=np.where(np.isfinite(dev+vol+r15),
          np.where((abs(dev)>np.maximum(15,2*vol))&(abs(r15)<4*np.maximum(vol,3)),-np.sign(dev),0),np.nan)
    residual=r15-basket
    s11=np.where(np.isfinite(residual+vol),np.where(abs(residual)>np.maximum(25,3*vol),-np.sign(residual),0),np.nan)
    # Transition from slower return to opposite short-term trend on expansion.
    oldtrend=shift(ret(c,15),5)
    s12=np.where(np.isfinite(oldtrend+r5+short+prior),
          np.where((short>1.3*prior)&(oldtrend*r5<0)&(abs(r5)>np.maximum(12,2*prior)),np.sign(r5),0),np.nan)
    up=np.zeros(n,np.uint16); dn=up.copy(); valid=up.copy()
    for i,v in zip(IDS,(s2,s6,s7,s8,s9,s10,s11,s12)):
        bit=np.uint16(1<<(i-1))
        up[v==1]|=bit; dn[v==-1]|=bit; valid[np.isfinite(v)]|=bit
    return up,dn,valid


def forward(x,h,end):
    """Gross bps on entry notional; delayed entry and exit; no cross-split labels."""
    n=len(x); out=np.full(n,np.nan)
    stop=min(end,n)-DELAY-h
    if stop<=0:return out
    i=np.arange(stop); a=i+DELAY; b=a+h
    p=x[:,0]; q=x[:,5]
    ok=np.isfinite(p[a]+p[b])&(p[a]>0)&(p[b]>0)&(q[a]>0)&(q[b]>0)
    # Reject missing path rows; no forward fill.
    available=np.r_[0,np.cumsum(~np.isfinite(p))]
    ok &= available[b+1]==available[a]
    out[i[ok]]=(p[b[ok]]/p[a[ok]]-1)*10000
    return out


def read_data(path):
    with np.load(path,allow_pickle=False) as z:
        return z["values"],int(z["first_ms"]),int(z["step_ms"])


def run(source,cache,report):
    source=Path(source); cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/"manifest.json").read_text())
    inventory=json.loads((source/"snapshot-checksums.json").read_text())
    for name,meta in inventory["files"].items():
        p=source/name
        if p.stat().st_size!=meta["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError("source checksum mismatch "+name)
    perps=sorted(r["symbol"] for r in manifest["records"] if r["market"]=="futures/um" and r["rows"]==30*DAY)
    spotset={r["symbol"] for r in manifest["records"] if r["market"]=="spot" and r["rows"]==30*DAY}
    if len(perps)<80 or "BTCUSDT" not in perps: raise ValueError("insufficient complete panel")
    btc,first,step=read_data(source/"futures_um-BTCUSDT.npz")
    assert step==60000 and len(btc)==30*DAY
    close=[]
    for s in perps:
        x,f,st=read_data(source/("futures_um-"+s+".npz"))
        if f!=first or st!=step or len(x)!=len(btc): raise ValueError("misaligned "+s)
        close.append(x[:,3])
    relatives=np.stack([ret(c,15) for c in close])
    totals=np.nansum(relatives,axis=0); counts=np.isfinite(relatives).sum(axis=0)
    audits={(part,side,h,c):MaskAudit() for part in ("discovery","validation") for side in (1,-1) for h in HORIZONS for c in COSTS}
    supports=np.zeros((2,13),np.int64)
    bits=np.array([i.bit_count() for i in range(4096)])
    availability=np.zeros(12,np.int64); files=[]
    for j,s in enumerate(perps):
        x,_,_=read_data(source/("futures_um-"+s+".npz"))
        spot=None
        if s in spotset:
            sp,f,st=read_data(source/("spot-"+s+".npz"))
            if (f,st,len(sp))!=(first,step,len(x)): raise ValueError("spot misalignment")
            spot=sp[:,3]
        den=counts-np.isfinite(relatives[j])
        basket=np.divide(totals-np.nan_to_num(relatives[j]),den,out=np.full(len(x),np.nan),where=den>0)
        up,dn,valid=mask_votes(x,btc[:,3],basket,spot)
        if s=="BTCUSDT":
            up &= np.uint16(4095^2);dn &= np.uint16(4095^2);valid &= np.uint16(4095^2)
        liquid=rolling(x[:,5],15)>=MIN_QUOTE_15M
        labels=np.stack([np.where(np.arange(len(x))<SPLIT,forward(x,h,SPLIT),forward(x,h,LOCK))[:LOCK] for h in HORIZONS]).astype(np.float32)
        labels[:,:CAL]=np.nan
        labels[:,~liquid[:LOCK]]=np.nan
        for i in range(12): availability[i]+=np.count_nonzero((valid[CAL:LOCK]&(1<<i))!=0)
        for si,mask in enumerate((up,dn)):
            supports[si]+=np.bincount(bits[mask[CAL:LOCK][liquid[CAL:LOCK]]],minlength=13)
        for part,lo,hi in (("discovery",CAL,SPLIT),("validation",SPLIT,LOCK)):
            for k,h in enumerate(HORIZONS):
                g=labels[k,lo:hi]
                for side,mask in ((1,up),(-1,dn)):
                    for c in COSTS: audits[part,side,h,c].add(mask[lo:hi],side*g,c)
        file=cache/(s+".npz")
        np.savez_compressed(file,first_ms=np.int64(first),step_ms=np.int64(step),
          long_mask=up[:LOCK],short_mask=dn[:LOCK],available_mask=valid[:LOCK],
          liquid=liquid[:LOCK],gross_bps=labels,horizons=np.array(HORIZONS),version=np.array(VERSION))
        files.append(file.name)
        print("Features",s,flush=True)
    allowed=sum(1<<(i-1) for i in IDS)
    masks=[i for i in range(1,4096) if i&~allowed==0]
    candidates=[]
    for side in (1,-1):
        for h in HORIZONS:
            for c in COSTS:
                d=audits["discovery",side,h,c].report()
                for m in masks:
                    if d["labeled"][m]>=200:
                        candidates.append(dict(side=side,horizon=h,cost_bps=c,mask=m,
                          signals=[i for i in IDS if m&(1<<(i-1))],
                          discovery_n=int(d["labeled"][m]),discovery_mean_bps=float(d["mean_net_bps"][m]),
                          discovery_win_rate=float(d["win_rate"][m])))
    # Selection uses discovery only. Different cost scenarios may duplicate a policy.
    candidates.sort(key=lambda a:(-a["discovery_mean_bps"],-a["discovery_n"],a["mask"],a["side"],a["horizon"],a["cost_bps"]))
    # Freeze the 100 policies per cost scenario before looking at validation.
    shortlist=[a for c in COSTS for a in [v for v in candidates if v["cost_bps"]==c][:100]]
    for a in shortlist:
        v=audits["validation",a["side"],a["horizon"],a["cost_bps"]].report();m=a["mask"]
        a["validation_n"]=int(v["labeled"][m])
        a["validation_mean_bps"]=float(v["mean_net_bps"][m]) if a["validation_n"] else None
        a["validation_win_rate"]=float(v["win_rate"][m]) if a["validation_n"] else None
    meta=dict(version=VERSION,source_run=inventory["source_run"],source_rows=manifest["total_rows"],
      source_start=manifest["start"],perps=len(perps),paired=len(set(perps)&spotset),
      calibration_days=7,discovery_days=13,validation_days=5,locked_days=5,
      available_signal_ids=list(IDS),availability=availability.tolist(),supports=supports.tolist(),
      delay_minutes_after_close=1,horizons=list(HORIZONS),cost_scenarios_bps=list(COSTS),
      potential_candidates=len(masks)*2*len(HORIZONS)*len(COSTS),eligible_candidates=len(candidates),
      shortlist=shortlist,warning="Overlapping event study, hypothetical cost proxies, no funding or L2 fills, no portfolio results or final holdout.")
    (cache/"manifest.json").write_text(json.dumps(dict(meta={k:v for k,v in meta.items() if k!="shortlist"},files=files),indent=2))
    Path(report).parent.mkdir(parents=True,exist_ok=True)
    Path(report).write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("Candidate policies:",len(candidates),"shortlisted:",len(shortlist),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",default="micro-data");p.add_argument("--cache",default="micro-features");p.add_argument("--report",default="site/micro-screen-v1.json")
    a=p.parse_args();run(a.source,a.cache,a.report)
if __name__=="__main__":main()
