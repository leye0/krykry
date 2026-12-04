"""Sequential paper portfolio experiments using frozen minute-v1 features."""
import argparse
import json
from pathlib import Path
import numpy as np
from .micro_features import CAL,SPLIT,LOCK,DELAY,DAY,HORIZONS,COSTS,IDS

INITIAL=50.
MIN_ORDER=15.  # CAD proxy, not venue verification
SIZES=(15.,25.,50.)
BITS=np.array([i.bit_count() for i in range(4096)],dtype=np.int8)


def select(mask,opposite,liquid,required=0,quorum=1,majority=False):
    """Select one asset per minute using only available causal masks.
    Arrays are time x alphabetical symbol. Highest agreement, alphabetical tie.
    Returns -1 for no opportunity. Future labels are never consulted.
    """
    count=BITS[mask]
    eligible=liquid & (count>=quorum) & ((mask&required)==required)
    if majority: eligible &= count>BITS[opposite]
    score=np.where(eligible,count,-1)
    best=score.argmax(axis=1)
    return np.where(score[np.arange(len(score)),best]>=0,best,-1)


def simulate(chosen, gross, side, h, cost, size, lo, hi):
    """Independent CAD50 portfolio, one position at a time, no leverage.
    Gross is open-to-open return per initial notional. Missing selected
    outcome aborts the simulation; it is not silently skipped.
    """
    if side not in (-1,1) or h<1 or cost<0 or size<MIN_ORDER:
        raise ValueError("invalid policy")
    cash=INITIAL; peak=cash; dd=0.; fees=0.; wins=0; trades=0; busy=0
    next_t=lo; bad=None; status="complete"; daily={}; used=[]
    for t in np.flatnonzero(chosen[lo:max(lo,hi-DELAY-h)]>=0)+lo:
        t=int(t)
        if t<next_t:continue
        # Reserve estimated cost at entry. Fixed CAD cap, scale down if needed.
        notional=min(size,cash/(1+cost/10000))
        if notional<MIN_ORDER:
            status="below_minimum";break
        j=int(chosen[t])
        g=float(gross[t,j])*side
        if not np.isfinite(g):
            status="unresolved_fill";bad=t;break
        fee=notional*cost/10000
        pnl=notional*g/10000-fee
        exit_t=t+DELAY+h
        cash+=pnl; fees+=fee; wins+=pnl>0;trades+=1;busy+=h
        next_t=exit_t
        peak=max(peak,cash);dd=min(dd,cash/peak-1)
        daily[exit_t//DAY]=cash
        used.append(j)
        if cash<=0:
            status="insolvent_proxy";break
    curve=[];v=INITIAL
    for day in range(lo//DAY,(hi-1)//DAY+1):
        v=daily.get(day,v);curve.append(round(v,6))
    return dict(status=status,unresolved_minute=bad,ending_cad=round(cash,6),
      return_pct=round(100*(cash/INITIAL-1),6),trades=trades,wins=wins,
      win_rate=wins/trades if trades else None,estimated_cost_cad=round(fees,6),
      realized_drawdown_pct=round(dd*100,6),exposure_pct=100*busy/(hi-lo),
      assets_traded=len(set(used)),daily_realized_cad=curve)


def run(cache,screen,out):
    cache=Path(cache);meta=json.loads((cache/"manifest.json").read_text())
    report=json.loads(Path(screen).read_text())
    if meta["meta"]["version"]!="minute-v1" or report["version"]!="minute-v1":
        raise ValueError("unexpected feature version")
    files=sorted(meta["files"]);n=LOCK
    up=[];dn=[];liq=[];labels=[];first=None
    for f in files:
        with np.load(cache/f,allow_pickle=False) as z:
            if str(z["version"])!="minute-v1" or tuple(z["horizons"])!=HORIZONS or int(z["step_ms"])!=60000:
                raise ValueError("feature schema mismatch "+f)
            if first is None:first=int(z["first_ms"])
            if first!=int(z["first_ms"]) or len(z["long_mask"])!=n:
                raise ValueError("feature alignment "+f)
            u,d,v=z["long_mask"],z["short_mask"],z["available_mask"]
            if np.any(u&d) or np.any((u|d)&~v):raise ValueError("invalid masks")
            up.append(u);dn.append(d);liq.append(z["liquid"]);labels.append(z["gross_bps"])
    up=np.stack(up,axis=1);dn=np.stack(dn,axis=1);liq=np.stack(liq,axis=1)
    gross=np.stack(labels,axis=2)
    if gross.shape!=(len(HORIZONS),n,len(files)):raise ValueError("label shape")
    # All original shortlisted policies, not cherry-picked by validation.
    policies={(a["side"],a["mask"],a["horizon"],a["cost_bps"],0,False) for a in report["shortlist"]}
    # Full quorum grid; majority optional. Unanimity over 8 possible proxies,
    # not 12; missing never counts as support.
    for side in (1,-1):
        for q in range(1,len(IDS)+1):
            for h in HORIZONS:
                for c in COSTS:
                    for majority in (False,True):
                        policies.add((side,0,h,c,q,majority))
    # Compute discovery results first, then freeze a bounded validation list.
    groups={}
    for side,m,h,c,q,majority in sorted(policies):
        groups.setdefault((side,m,q,majority),[]).append((h,c))
    results=[]
    for (side,m,q,majority),variants in groups.items():
        mask,opp=(up,dn) if side==1 else (dn,up)
        choice=select(mask,opp,liq,m,max(1,q),majority)
        for h,c in variants:
            g=gross[HORIZONS.index(h)]
            for size in SIZES:
                d=simulate(choice,g,side,h,c,size,CAL,SPLIT)
                results.append(dict(side=side,mask=m,quorum=q,majority=majority,
                    horizon=h,cost_bps=c,size_cap_cad=size,discovery=d))
    # Rank independently per cost and family; keep at most 30 for each bucket.
    eligible=[r for r in results if r["discovery"]["status"]=="complete" and r["discovery"]["trades"]>=20]
    eligible.sort(key=lambda r:(-r["discovery"]["ending_cad"],-r["discovery"]["trades"],
      r["side"],r["mask"],r["quorum"],r["horizon"],r["size_cap_cad"],r["majority"]))
    shortlist=[]
    for c in COSTS:
        for family in ("subset","quorum"):
            shortlist.extend([r for r in eligible if r["cost_bps"]==c and
                ("subset" if r["mask"] else "quorum")==family][:30])
    for r in shortlist:
        side,m,q,majority=r["side"],r["mask"],r["quorum"],r["majority"]
        mask,opp=(up,dn) if side==1 else (dn,up)
        # Only validation period is scanned for validation selection.
        selected=select(mask[SPLIT:LOCK],opp[SPLIT:LOCK],liq[SPLIT:LOCK],m,max(1,q),majority)
        choice=np.full(n,-1,dtype=np.int64);choice[SPLIT:LOCK]=selected
        r["validation"]=simulate(choice,gross[HORIZONS.index(r["horizon"])],side,r["horizon"],r["cost_bps"],r["size_cap_cad"],SPLIT,LOCK)
    summary=[]
    for c in COSTS:
        for family in ("subset","quorum"):
            a=[r for r in results if r["cost_bps"]==c and ("subset" if r["mask"] else "quorum")==family]
            b=[r for r in shortlist if r["cost_bps"]==c and ("subset" if r["mask"] else "quorum")==family]
            summary.append(dict(cost_bps=c,family=family,tested=len(a),
              discovery_positive=sum(r["discovery"]["status"]=="complete" and r["discovery"]["ending_cad"]>INITIAL for r in a),
              unresolved=sum(r["discovery"]["status"]=="unresolved_fill" for r in a),
              validation_tested=len(b),positive_both=sum(r["discovery"]["ending_cad"]>INITIAL and
                r["validation"]["status"]=="complete" and r["validation"]["ending_cad"]>INITIAL and r["validation"]["trades"]>=10 for r in b)))
    output=dict(version="portfolio-v1",feature_version="minute-v1",initial_cad=INITIAL,
      minimum_order_proxy_cad=MIN_ORDER,positions_max=1,capital_reset_between_partitions=True,
      candidate_count=len(results),eligible_count=len(eligible),summary=summary,shortlist=shortlist,
      warning="Paper proxy: no funding, FX, observed bid/ask, intra-position drawdown, margin/liquidation or fees schedule verification. Drawdown and daily curve are realized only. No final holdout access.")
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(output,indent=2,allow_nan=False))
    print("Portfolios:",len(results),"eligible:",len(eligible),"validated:",len(shortlist),flush=True)
    print(json.dumps(summary),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",default="micro-features")
    p.add_argument("--screen",default="micro-screen-v1.json")
    p.add_argument("--out",default="site/micro-portfolio-v1.json")
    a=p.parse_args();run(a.cache,a.screen,a.out)
if __name__=="__main__":main()
