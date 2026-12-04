"""Minute-v2: causal detector variants, time-aware subset screening, paper replay."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from .micro_features import CAL,SPLIT,LOCK,DAY,DELAY,HORIZONS,COSTS,IDS,shift,rolling,mean,ret,read_data

VERSION="minute-v2"
WINDOWS=((3,10,30),(5,15,60),(15,45,120))
INTENSITIES=(0.7,1.0,1.4)
MEMORIES=(1,3,10)
BANKS=list(itertools.product(range(3),range(3),MEMORIES))
BINS=1<<len(IDS)
BITS=np.array([i.bit_count() for i in range(BINS)],np.int8)
DAYS=(SPLIT-CAL)//DAY
MIN_LIQ=15000.
SIZES=(15.,25.,50.)
INITIAL=50.
MAX_EXIT_DELAY=3


def vote(condition, direction, known):
    return np.where(known,np.where(condition,direction,0),np.nan)


def variants(x,btc,basket,spot,window,strength):
    """Vote on completed bars only. M06 calibration uses only days 0–6."""
    a,b,k=window
    c=x[:,3];r=ret(c,1);ra=ret(c,a);rb=ret(c,b)
    v=np.sqrt(mean(r*r,k));lead=ret(btc,a);gap=lead-ra
    s2=vote((abs(lead)>strength*np.maximum(12,2*v))&
       (np.sign(lead)*gap>strength*np.maximum(8,v)),np.sign(lead),np.isfinite(gap+v))
    s6=np.full(len(c),np.nan)
    # Calibration outcome follows the same delayed close convention.
    gross,code,delay=execution_labels(x,a,CAL,0)
    for hour in range(24):
        y=gross[:CAL][(np.arange(min(CAL,len(c)))//60)%24==hour]
        y=y[np.isfinite(y)]
        m=y.mean() if len(y)>=100 else np.nan
        ids=np.arange(CAL,len(c))
        s6[ids[(ids//60)%24==hour]]=np.sign(m) if np.isfinite(m) and abs(m)>=2*strength else (0 if np.isfinite(m) else np.nan)
    s7=np.full(len(c),np.nan)
    if spot is not None:
        with np.errstate(divide="ignore",invalid="ignore"):
            basis=np.log(c/spot)*10000
        dev=basis-mean(basis,k)
        s7=vote(abs(dev)>=10*strength,-np.sign(dev),np.isfinite(dev))
    q=x[:,5];buy=x[:,8]
    with np.errstate(divide="ignore",invalid="ignore"):
        flow=(2*rolling(buy,a)-rolling(q,a))/rolling(q,a)
        last=(2*buy-q)/q
    old=shift(flow,1)
    s8=vote((abs(old)>.35*strength)&(-np.sign(old)*last>.15*strength)&
            (np.sign(old)*ra>10*strength),-np.sign(old),np.isfinite(old+last+ra))
    short=np.sqrt(mean(r*r,a));prior=shift(v,1)
    comp=shift(short,1)<.65*prior
    s9=vote(comp&(abs(r)>strength*np.maximum(8,1.5*prior)),np.sign(r),np.isfinite(shift(short,1)+prior+r))
    with np.errstate(divide="ignore",invalid="ignore"):
        vw=rolling(q,b)/rolling(x[:,4],b)
        dev=np.log(c/vw)*10000
    s10=vote((abs(dev)>strength*np.maximum(15,2*v))&
             (abs(rb)<4*np.maximum(v,3)),-np.sign(dev),np.isfinite(dev+v+rb))
    residual=rb-basket
    s11=vote(abs(residual)>strength*np.maximum(25,3*v),-np.sign(residual),np.isfinite(residual+v))
    oldtrend=shift(ret(c,b),a)
    s12=vote((short>1.3*prior)&(oldtrend*ra<0)&
             (abs(ra)>strength*np.maximum(12,2*prior)),np.sign(ra),np.isfinite(oldtrend+ra+short+prior))
    return np.stack((s2,s6,s7,s8,s9,s10,s11,s12))


def memory_masks(votes,window):
    """Recent concordance: a vote may persist within window unless opposite or
    unavailable data occur. A window containing both signs abstains."""
    n=votes.shape[1];up=np.zeros(n,np.uint8);dn=up.copy();avail=up.copy()
    for i,v in enumerate(votes):
        known=np.isfinite(v)
        if window==1:
            u=v==1;d=v==-1;ok=known
        else:
            ok=rolling(known.astype(float),window)==window
            plus=rolling((v==1).astype(float),window)>0
            minus=rolling((v==-1).astype(float),window)>0
            u=ok&plus&~minus;d=ok&minus&~plus
        bit=np.uint8(1<<i)
        up[u]|=bit;dn[d]|=bit;avail[ok]|=bit
    return up,dn,avail


def execution_labels(x,h,end,start):
    """Decision t after close; entry at close of minute t+DELAY, exit at
    close of t+DELAY+h or first nonempty bar within 3 min.
    Code 0 = outside domain; 1 = entry cancelled; 2 = completed;
    3 = opened but exit unresolved. No future selection from these labels.
    """
    n=len(x);g=np.full(n,np.nan,np.float32);code=np.zeros(n,np.uint8);delay=np.zeros(n,np.uint8)
    end=min(end,n);stop=end-DELAY-h-MAX_EXIT_DELAY
    if stop<=start:return g,code,delay
    i=np.arange(start,stop);a=i+DELAY;b=a+h
    price=x[:,3];q=x[:,5];valid=np.isfinite(price)&(price>0)&np.isfinite(q)&(q>0)
    code[i]=1
    ok=valid[a]
    i,a,b=i[ok],a[ok],b[ok];code[i]=3
    for wait in range(MAX_EXIT_DELAY+1):
        done=valid[b+wait]
        ii=i[done];aa=a[done];bb=b[done]+wait
        g[ii]=(price[bb]/price[aa]-1)*10000
        code[ii]=2;delay[ii]=wait
        i,a,b=i[~done],a[~done],b[~done]
    return g,code,delay


def transform(a):
    out=np.array(a,copy=True)
    for bit in range(len(IDS)):
        w=1<<bit;z=out.reshape(*out.shape[:-1],-1,2,w)
        z[...,0,:]+=z[...,1,:]
    return out


def select(mask,opp,liquid,volume,required):
    """Causal support first, then prior 15-minute quote volume. Stable symbol tie."""
    ok=liquid&((mask&required)==required)
    score=np.where(ok,BITS[mask],-1)
    mx=score.max(axis=1)
    v=np.where(ok&(score==mx[:,None]),volume,-1)
    idx=v.argmax(axis=1)
    return np.where(mx>=0,idx,-1)


def simulate(choice,g,code,delay,side,h,cost,size,lo,hi):
    cash=INITIAL;peak=cash;dd=0.;fees=0.;wins=0;trades=0;cancelled=0;unresolved=0;next_t=lo
    daily=np.zeros((hi-lo+DAY-1)//DAY);daily_count=np.zeros(len(daily),int)
    largest=0.;status="complete"
    for t in np.flatnonzero(choice[lo:hi]>=0)+lo:
        if t<next_t or t+DELAY+h+MAX_EXIT_DELAY>=hi:continue
        j=int(choice[t]);state=int(code[t,j])
        if state==1:
            cancelled+=1;next_t=t+DELAY+1;continue
        if state!=2 or not np.isfinite(g[t,j]):
            unresolved+=1;status="unresolved_exit" if state==3 else "invalid_label";break
        notional=min(size,cash/(1+cost/10000))
        if notional<15:
            status="below_minimum";break
        fee=notional*cost/10000
        pnl=notional*(side*float(g[t,j])-cost)/10000
        cash+=pnl;fees+=fee;wins+=pnl>0;trades+=1
        exit_t=t+DELAY+h+int(delay[t,j]);next_t=exit_t
        day=(exit_t-lo)//DAY;daily[day]+=pnl;daily_count[day]+=1
        largest=max(largest,abs(pnl));peak=max(peak,cash);dd=min(dd,cash/peak-1)
        if cash<=0:
            status="insolvent_proxy";break
    gain=cash-INITIAL;best=float(daily.max()) if len(daily) else 0.
    return dict(status=status,ending_cad=round(cash,6),return_pct=round(100*gain/INITIAL,6),
      trades=trades,cancelled_entries=cancelled,unresolved=unresolved,
      win_rate=wins/trades if trades else None,estimated_cost_cad=round(fees,6),
      realized_drawdown_pct=round(100*dd,6),positive_days=int((daily>0).sum()),
      active_days=int((daily_count>0).sum()),best_day_cad=round(best,6),
      gain_without_best_day_cad=round(gain-best,6),largest_absolute_trade_cad=round(largest,6),
      daily_realized_cad=(INITIAL+np.cumsum(daily)).round(6).tolist())


def run(source,cache,report):
    source=Path(source);cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/"manifest.json").read_text())
    inv=json.loads((source/"snapshot-checksums.json").read_text())
    for name,m in inv["files"].items():
        p=source/name
        if p.stat().st_size!=m["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest()!=m["sha256"]:
            raise ValueError("source checksum mismatch "+name)
    syms=sorted(r["symbol"] for r in manifest["records"] if r["market"]=="futures/um" and r["rows"]==30*DAY)
    spotset={r["symbol"] for r in manifest["records"] if r["market"]=="spot" and r["rows"]==30*DAY}
    if len(syms)<80 or "BTCUSDT" not in syms:raise ValueError("panel incomplete")
    raw=[];first=None
    for s in syms:
        x,f,st=read_data(source/("futures_um-"+s+".npz"))
        if first is None:first=f
        if f!=first or st!=60000 or len(x)!=30*DAY:raise ValueError("unaligned source")
        raw.append(x[:LOCK])
    btc=raw[syms.index("BTCUSDT")][:,3]
    rel=[np.stack([ret(x[:,3],w[1]) for x in raw]) for w in WINDOWS]
    totals=[np.nansum(z,axis=0) for z in rel];counts=[np.isfinite(z).sum(axis=0) for z in rel]
    shape=(len(BANKS),2,len(HORIZONS),DAYS,BINS)
    sums=np.zeros(shape);nums=np.zeros(shape,np.int64)
    d=(np.arange(CAL,SPLIT)-CAL)//DAY
    n=LOCK;allup=np.zeros((len(BANKS),n,len(syms)),np.uint8);alldn=allup.copy()
    allvol=np.zeros((n,len(syms)),np.float32);allliq=np.zeros((n,len(syms)),bool)
    allg=np.full((len(HORIZONS),n,len(syms)),np.nan,np.float32)
    allcode=np.zeros(allg.shape,np.uint8);alldelay=allcode.copy()
    anomaly=[];execution_counts=np.zeros((len(HORIZONS),4),np.int64)
    for j,(s,x) in enumerate(zip(syms,raw)):
        spot=None
        if s in spotset:
            sp,f,st=read_data(source/("spot-"+s+".npz"))
            if f!=first or st!=60000 or len(sp)!=30*DAY:raise ValueError("spot misalignment")
            spot=sp[:LOCK,3]
        vol=rolling(x[:,5],15);liquid=vol>=MIN_LIQ
        allvol[:,j]=np.nan_to_num(vol,nan=0).astype(np.float32);allliq[:,j]=liquid
        for hidx,h in enumerate(HORIZONS):
            for lo,hi in ((CAL,SPLIT),(SPLIT,LOCK)):
                g,code,delay=execution_labels(x,h,hi,lo)
                allg[hidx,lo:hi,j]=g[lo:hi];allcode[hidx,lo:hi,j]=code[lo:hi];alldelay[hidx,lo:hi,j]=delay[lo:hi]
                if lo==CAL:
                    execution_counts[hidx]+=np.bincount(code[lo:hi][liquid[lo:hi]],minlength=4)
                    extreme=np.flatnonzero(np.isfinite(g[lo:hi])&(abs(g[lo:hi])>=2500)&liquid[lo:hi])+lo
                    for t in extreme[:10]:
                        anomaly.append(dict(symbol=s,horizon=h,minute=int(t),gross_bps=float(g[t])))
        valid_masks=[]
        for wi,w in enumerate(WINDOWS):
            den=counts[wi]-np.isfinite(rel[wi][j])
            basket=np.divide(totals[wi]-np.nan_to_num(rel[wi][j]),den,out=np.full(n,np.nan),where=den>0)
            for ti,th in enumerate(INTENSITIES):
                vv=variants(x,btc,basket,spot,w,th)
                if s=="BTCUSDT":vv[0]=np.nan
                for mem in MEMORIES:
                    bi=BANKS.index((wi,ti,mem));u,v,known=memory_masks(vv,mem)
                    allup[bi,:,j]=u;alldn[bi,:,j]=v;valid_masks.append(known)
                    for si,mask in enumerate((u,v)):
                        m=mask[CAL:SPLIT].astype(np.int64);keys=d*BINS+m
                        eligible=(m>0)&liquid[CAL:SPLIT]
                        for hi in range(len(HORIZONS)):
                            g=allg[hi,CAL:SPLIT,j]
                            ok=eligible&np.isfinite(g)
                            idx=keys[ok];val=g[ok].astype(float)*(1 if si==0 else -1)
                            nums[bi,si,hi]+=np.bincount(idx,minlength=DAYS*BINS).reshape(DAYS,BINS)
                            sums[bi,si,hi]+=np.bincount(idx,weights=val,minlength=DAYS*BINS).reshape(DAYS,BINS)
        np.savez_compressed(cache/(s+".npz"),version=np.array(VERSION),first_ms=np.int64(first),
           long_mask=allup[:,:,j],short_mask=alldn[:,:,j],available_mask=np.stack(valid_masks),
           prior_quote_volume=allvol[:,j],liquid=liquid,gross_bps=allg[:,:,j],
           execution_code=allcode[:,:,j],exit_delay=alldelay[:,:,j])
        print("Variants",s,flush=True)
    nums=transform(nums);sums=transform(sums)
    candidates=[]
    for bi in range(len(BANKS)):
        for si in range(2):
            for hi,h in enumerate(HORIZONS):
                count=nums[bi,si,hi];gross=sums[bi,si,hi];total=count.sum(axis=0)
                for cost in COSTS:
                    net=gross-cost*count
                    totalnet=net.sum(axis=0);active=(count>0).sum(axis=0)
                    positive=(net>0).sum(axis=0);best=net.max(axis=0)
                    eligible=(total>=200)&(active>=8)&(positive>=6)&(totalnet>best)
                    for m in np.flatnonzero(eligible[1:])+1:
                        candidates.append(dict(bank=bi,side=1 if si==0 else -1,horizon=h,cost_bps=cost,
                         mask=int(m),signals=[s for i,s in enumerate(IDS) if m&(1<<i)],
                         discovery_n=int(total[m]),discovery_mean_bps=float(totalnet[m]/total[m]),
                         positive_days=int(positive[m]),active_days=int(active[m]),
                         leave_best_day_net_bps=float(totalnet[m]-best[m])))
    candidates.sort(key=lambda r:(-r["discovery_mean_bps"],-r["positive_days"],-r["discovery_n"],r["bank"],r["mask"]))
    # Balanced shortlist: fast <=30m, medium <=120m, 240m; both sides and costs.
    def band(h):return "fast" if h<=30 else "medium" if h<=120 else "slow"
    short=[];bucket={}
    for r in candidates:
        key=(r["side"],r["cost_bps"],band(r["horizon"]))
        if bucket.get(key,0)>=10:continue
        short.append(r);bucket[key]=bucket.get(key,0)+1
    portfolios=[]
    for r in short:
        bi=r["bank"];side=r["side"];h=r["horizon"];hi=HORIZONS.index(h)
        u,v=(allup[bi],alldn[bi]) if side==1 else (alldn[bi],allup[bi])
        choice=select(u,v,allliq,allvol,r["mask"])
        for size in SIZES:
            p=simulate(choice,allg[hi],allcode[hi],alldelay[hi],side,h,r["cost_bps"],size,CAL,SPLIT)
            portfolios.append(dict(**r,size_cap_cad=size,discovery=p))
    # Freeze selection on discovery alone; require portfolio robustness too.
    eligible=[r for r in portfolios if r["discovery"]["status"]=="complete" and
        r["discovery"]["trades"]>=20 and r["discovery"]["gain_without_best_day_cad"]>0]
    eligible.sort(key=lambda r:(-r["discovery"]["ending_cad"],-r["discovery"]["trades"],r["bank"],r["mask"]))
    validation=[];bucket={}
    for r in eligible:
        key=(r["side"],r["cost_bps"],band(r["horizon"]))
        if bucket.get(key,0)>=10:continue
        bucket[key]=bucket.get(key,0)+1;validation.append(r)
    for r in validation:
        bi=r["bank"];side=r["side"];h=r["horizon"];hi=HORIZONS.index(h)
        u,v=(allup[bi],alldn[bi]) if side==1 else (alldn[bi],allup[bi])
        choice=select(u,v,allliq,allvol,r["mask"])
        r["validation"]=simulate(choice,allg[hi],allcode[hi],alldelay[hi],side,h,r["cost_bps"],r["size_cap_cad"],SPLIT,LOCK)
    results=dict(version=VERSION,banks=[dict(window=list(WINDOWS[w]),strength=INTENSITIES[t],memory=m) for w,t,m in BANKS],
      symbols=len(syms),source_commit="8ab8416dd18d9f4198183965de764f263f6dec89",
      signals=list(IDS),mask_encoding="compact 8-bit; bit i corresponds to signals[i]",
      potential_candidates=len(BANKS)*(BINS-1)*2*len(HORIZONS)*len(COSTS),
      robust_event_candidates=len(candidates),event_shortlist=len(short),portfolios_tested=len(portfolios),
      eligible_portfolios=len(eligible),validated=len(validation),validation=validation,
      execution_counts_by_horizon=execution_counts.tolist(),execution_codes=["outside","entry_cancelled","completed","exit_unresolved"],
      horizons=list(HORIZONS),extreme_discovery_examples=anomaly[:100],
      warning="Reused validation is exploratory, final 5 days excluded. Hypothetical close-price proxy and costs; no funding, FX, mark/liquidation, book or true fillability. Event counts overlap.")
    (cache/"manifest.json").write_text(json.dumps(dict(version=VERSION,banks=results["banks"],signals=list(IDS),
          files=[s+".npz" for s in syms],horizons=list(HORIZONS),first_ms=first),indent=2))
    Path(report).parent.mkdir(parents=True,exist_ok=True)
    Path(report).write_text(json.dumps(results,indent=2,allow_nan=False))
    print("Candidates",results["potential_candidates"],"robust",len(candidates),"portfolios",len(portfolios),"validation",len(validation),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",default="micro-data");p.add_argument("--cache",default="micro-variants")
    p.add_argument("--report",default="site/micro-variants-v2.json");a=p.parse_args();run(a.source,a.cache,a.report)

if __name__=="__main__":main()
