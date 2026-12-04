"""Isolated-margin short-horizon paper stress search, no orders or final holdout."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from numba import njit
from .micro_features import CAL,SPLIT,LOCK,DAY,DELAY,HORIZONS
from .micro_variants import BITS,IDS

LEV=(1,2,3,5,10,20)
MARGINS=(5.,10.,15.,25.,50.)
H=(1,2,5,10,15,30)
STOPS=(10,25,50,100)
TARGETS=(20,50,100,200)
COSTS=(9,19,39,60)
MIN_NOTIONAL=15. # CAD proxy, not venue minimum verification
MAINT=.005 # hypothetical maintenance margin fraction
FUNDING_BPS=5. # adverse stress per crossed UTC hour
EXIT_GRACE=3
INITIAL=50.
# path state: 0 no decision, 1 cancelled entry, 2 timed, 3 stop, 4 target,
# 5 liquidation stress, 6 unresolved exit. Negative liquidation return is
# accounted as lost isolated margin plus entry cost (not twice).
GRID=list(itertools.product(LEV,H,STOPS,TARGETS))
RISK=list(itertools.product(MARGINS,COSTS))


def choice(mask,liquid,vol,required,quorum):
    n=BITS[mask]
    ok=liquid&(n>=quorum)&((mask&required)==required)
    score=np.where(ok,n,-1)
    best=score.max(axis=1)
    rank=np.where(ok&(score==best[:,None]),np.asarray(vol,dtype=np.float32),-1.)
    return np.where(best>=0,rank.argmax(axis=1),-1).astype(np.int16)


@njit(cache=True)
def paths(chosen,ohlcv,side,lev,h,stop,target,lo,hi):
    n=len(chosen)
    state=np.zeros(n,np.uint8);end=np.zeros(n,np.int32)
    move=np.zeros(n,np.float64);hours=np.zeros(n,np.int16)
    s=stop/10000.;p=target/10000.
    # conservative maintenance proxy. Actual tier, mark and fees differ.
    barrier=1./lev-MAINT-.001
    for t in range(lo,hi-DELAY-h-EXIT_GRACE):
        j=chosen[t]
        if j<0:continue
        e=t+DELAY
        entry=ohlcv[e,j,3]
        if not np.isfinite(entry) or entry<=0 or ohlcv[e,j,4]<=0:
            state[t]=1;end[t]=e;continue
        state[t]=6;end[t]=e+h+EXIT_GRACE
        for k in range(e+1,e+h+EXIT_GRACE+1):
            op,high,low,close,q=ohlcv[k,j]
            if not (np.isfinite(op) and np.isfinite(high) and np.isfinite(low) and np.isfinite(close)):
                # Cannot infer price path through missing bars.
                break
            if q<=0:continue
            bad=low/entry-1. if side==1 else 1.-high/entry
            good=high/entry-1. if side==1 else 1.-low/entry
            gap=side*(op/entry-1.)
            if bad<=-barrier:
                state[t]=5;move[t]=-1./lev
            elif bad<=-s:
                state[t]=3;move[t]=min(-s,gap)
            elif good>=p:
                state[t]=4;move[t]=p
            elif k>=e+h:
                state[t]=2;move[t]=side*(close/entry-1.)
            else:
                continue
            end[t]=k
            # entry at bar close; use integer hour of following minute.
            hours[t]=(k+1)//60-(e+1)//60
            break
    return state,end,move,hours


@njit(cache=True)
def replay(chosen,state,end,move,hours,side,lev,margin,cost,lo,hi):
    cash=INITIAL;peak=cash;dd=0.;fees=0.;funding=0.;trades=0;wins=0;cancel=0;liq=0;ambiguous=0
    t=lo;status=0
    daily=np.zeros((hi-lo+DAY-1)//DAY);active=np.zeros(len(daily),np.int32)
    outcomes=np.zeros(7,np.int32)
    while t<hi:
        if chosen[t]<0 or state[t]==0:
            t+=1;continue
        # Reserve margin + round-trip fee allowance + funding stress reserve.
        rate=cost/10000.;reserve=rate+FUNDING_BPS/10000.
        m=min(margin,cash/(1+lev*reserve))
        notional=m*lev
        if notional<MIN_NOTIONAL:
            status=1;break
        code=state[t]
        if code==1:
            cancel+=1;t=end[t]+1;continue
        if code==6:
            status=2;break
        entry_fee=notional*rate/2
        # Exit fee depends on exit notional, with an isolated loss cap.
        exit_value=max(0.,notional*(1+side*move[t]))
        exit_fee=exit_value*rate/2
        f=notional*hours[t]*FUNDING_BPS/10000.
        if code==5:
            pnl=-m-entry_fee
            fee=entry_fee;f=0.;liq+=1
        else:
            fee=entry_fee+exit_fee
            pnl=notional*move[t]-fee-f
            pnl=max(-m-entry_fee,pnl)
        cash+=pnl;fees+=fee;funding+=f;trades+=1;wins+=pnl>0
        outcomes[code]+=1
        day=(end[t]-lo)//DAY
        daily[day]+=pnl;active[day]+=1
        peak=max(peak,cash);dd=min(dd,cash/peak-1.)
        t=end[t]+1
        if cash<=0:
            status=1;break
    return (cash,dd,trades,wins,cancel,liq,fees,funding,status,daily,active,outcomes)


def summarize(r):
    cash,dd,trades,wins,cancel,liq,fees,funding,status,daily,active,outcomes=r
    best=float(daily.max())
    return dict(ending_cad=round(float(cash),6),return_pct=round(100*(float(cash)/INITIAL-1),6),
      realized_drawdown_pct=round(float(dd)*100,6),trades=int(trades),wins=int(wins),
      cancelled=int(cancel),liquidations_proxy=int(liq),estimated_fees_cad=round(float(fees),6),
      funding_stress_cad=round(float(funding),6),status=("complete","below_minimum","unresolved_exit")[status],
      positive_days=int((daily>0).sum()),active_days=int((active>0).sum()),
      gain_without_best_day_cad=round(float(cash-INITIAL-best),6),
      daily_realized_cad=(INITIAL+np.cumsum(daily)).round(6).tolist(),
      exit_counts={k:int(outcomes[i]) for i,k in ((2,"time"),(3,"stop"),(4,"target"),(5,"liquidation") )})


def load(cache,source):
    cache=Path(cache);source=Path(source)
    meta=json.loads((cache/"manifest.json").read_text())
    if meta["version"]!="minute-v2":raise ValueError("wrong feature version")
    syms=sorted(p[:-4] for p in meta["files"])
    n=LOCK;nb=len(meta["banks"])
    u=np.zeros((nb,n,len(syms)),np.uint8);d=u.copy()
    liq=np.zeros((n,len(syms)),bool);vol=np.zeros((n,len(syms)),np.float32)
    gross=np.full((len(H),n,len(syms)),np.nan,np.float32)
    prices=np.zeros((n,len(syms),5),np.float64)
    for j,s in enumerate(syms):
        with np.load(cache/(s+".npz"),allow_pickle=False) as z:
            if str(z["version"])!="minute-v2" or int(z["first_ms"])!=meta["first_ms"]:
                raise ValueError("feature mismatch "+s)
            u[:,:,j]=z["long_mask"];d[:,:,j]=z["short_mask"]
            liq[:,j]=z["liquid"];vol[:,j]=z["prior_quote_volume"]
            gross[:,:,j]=z["gross_bps"][[HORIZONS.index(h) for h in H]]
        with np.load(source/("futures_um-"+s+".npz"),allow_pickle=False) as z:
            if int(z["first_ms"])!=meta["first_ms"] or int(z["step_ms"])!=60000:
                raise ValueError("source alignment")
            prices[:,j]=z["values"][:LOCK,:5]
    return meta,u,d,liq,vol,gross,prices


def run(cache,source,out):
    meta,u,d,liq,vol,gross,prices=load(cache,source)
    # Independent discovery-only prescreen, balanced by side, fast/slow and
    # single vs convergence; no v2 validation results used.
    candidates=[]
    rules=[(1<<i,1) for i in range(len(IDS))]+[(0,q) for q in (2,3,4,5)]
    for b in range(len(meta["banks"])):
        for side,m in ((1,u[b]),(-1,d[b])):
            for req,q in rules:
                ch=choice(m[CAL:SPLIT],liq[CAL:SPLIT],vol[CAL:SPLIT],req,q)
                t=np.flatnonzero(ch>=0)
                if len(t)<200:continue
                for group,hs in (("1-5",H[:3]),("10-30",H[3:])):
                    best=None
                    for h in hs:
                        y=side*gross[H.index(h),CAL+t,ch[t]].astype(float)
                        ok=np.isfinite(y)
                        if ok.sum()<200:continue
                        net=y[ok]-19.
                        days=t[ok]//DAY
                        daily=np.bincount(days,weights=net,minlength=(SPLIT-CAL)//DAY)
                        score=float((net.sum()-daily.max())/len(net))
                        if best is None or score>best["screen_score_bps"]:
                            best=dict(bank=b,side=side,required=req,quorum=q,band=group,
                               screen_horizon=h,screen_score_bps=score,screen_n=int(ok.sum()))
                    if best is not None:candidates.append(best)
    candidates.sort(key=lambda r:(-r["screen_score_bps"],-r["screen_n"],r["bank"],r["required"],r["quorum"]))
    # At most 3 policies per side/band/family: 24 distinct screening slots.
    selected=[];seen=set();bucket={}
    for r in candidates:
        key=(r["side"],r["band"],"single" if r["required"] else "quorum")
        ident=(r["bank"],r["side"],r["required"],r["quorum"])
        if bucket.get(key,0)>=3 or ident in seen:continue
        bucket[key]=bucket.get(key,0)+1;seen.add(ident);selected.append(r)
    rows=[];audit=[]
    for i,r in enumerate(selected):
        m=u[r["bank"]] if r["side"]==1 else d[r["bank"]]
        ch=choice(m,liq,vol,r["required"],r["quorum"])
        # All leverage, stop, target, time, margin and cost combinations.
        for lev,h,stop,target in GRID:
            path=paths(ch,prices,r["side"],lev,h,stop,target,CAL,SPLIT)
            for margin,cost in RISK:
                raw=replay(ch,*path,r["side"],lev,margin,cost,CAL,SPLIT)
                cash,dd,trades,wins,cancel,liquidations,fees,funding,status,daily,active,outcomes=raw
                audit.append([i,lev,h,stop,target,margin,cost,float(cash),float(dd),int(trades),int(liquidations),int(status)])
                if status==0 and trades>=20 and liquidations==0 and cash-INITIAL-daily.max()>0:
                    rows.append(dict(policy=i,lev=lev,horizon=h,stop_bps=stop,target_bps=target,
                        margin_cad=margin,cost_bps=cost,discovery=summarize(raw)))
        print("Completed policy",i+1,"/",len(selected),flush=True)
    # Discovery only: prefer robust results, diversify by cost and leverage.
    rows.sort(key=lambda r:(-r["discovery"]["ending_cad"],-r["discovery"]["gain_without_best_day_cad"],
                           r["policy"],r["lev"],r["horizon"],r["stop_bps"],r["target_bps"],r["margin_cad"]))
    shortlist=[];bucket={}
    for r in rows:
        key=(r["cost_bps"],r["lev"])
        if bucket.get(key,0)>=5:continue
        bucket[key]=bucket.get(key,0)+1;shortlist.append(r)
    for r in shortlist:
        p=selected[r["policy"]];m=u[p["bank"]] if p["side"]==1 else d[p["bank"]]
        ch=choice(m,liq,vol,p["required"],p["quorum"])
        args=(r["horizon"],r["stop_bps"],r["target_bps"])
        path=paths(ch,prices,p["side"],r["lev"],*args,SPLIT,LOCK)
        r["validation"]=summarize(replay(ch,*path,p["side"],r["lev"],r["margin_cad"],r["cost_bps"],SPLIT,LOCK))
        base=paths(ch,prices,p["side"],1,*args,SPLIT,LOCK)
        r["validation_1x"]=summarize(replay(ch,*base,p["side"],1,r["margin_cad"],r["cost_bps"],SPLIT,LOCK))
    result=dict(version="leverage-v1",banks=meta["banks"],signals=meta["signals"],selected_policies=selected,
      prescreen_policies=len(candidates),grid_per_policy=len(GRID)*len(RISK),tested=len(audit),
      discovery_eligible=len(rows),validated=len(shortlist),shortlist=shortlist,
      assumptions=dict(initial_cad=INITIAL,minimum_notional_cad=MIN_NOTIONAL,maintenance_proxy=MAINT,
        funding_stress_bps_hour=FUNDING_BPS,isolated=True,one_position=True,
        stop_target_same_bar="adverse_first; liquidation stress before stop",
        fee_model="half roundtrip each side on actual entry/exit notional proxy"),
      audit_columns=["policy","lev","horizon","stop_bps","target_bps","margin_cad","cost_bps","ending_cad","realized_dd_fraction","trades","liquidations_proxy","status"],
      warning="Research stress proxy only. Traded OHLC not mark, unknown intrabar sequence and real fills, hypothetical funding and maintenance, no per-asset leverage limit or venue eligibility. Reused validation; last five days excluded.")
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    # Store complete compact discovery table persistently as compressed NPZ
    np.savez_compressed(out.with_name("micro-leverage-v1-grid.npz"),data=np.asarray(audit,dtype=np.float64),
        columns=np.asarray(result["audit_columns"]))
    print("Leverage simulations",len(audit),"eligible",len(rows),"validated",len(shortlist),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",default="micro-variants");p.add_argument("--source",default="micro-data")
    p.add_argument("--out",default="site/micro-leverage-v1.json");a=p.parse_args();run(a.cache,a.source,a.out)
if __name__=="__main__":main()
