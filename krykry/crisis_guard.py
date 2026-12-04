"""Causal, reversible crisis exposure overlay. Fixed hypotheses; no fitting."""
import json,time
from datetime import date
import numpy as np
from .settings import DATA,SITE
from .early_hybrid import load as load_early
from .multiyear import merge_market
from .formulas import make_data,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising
from .crisis_cycles import measures,classify
from .shock_hybrid import run
from .hybrid_rolling import compact,metrics,summarize,paired
from .seeds import FEE,SLIP,MINIMUM

NAMES=("btc_hold","btc_ema","dynamic","guard","progressive","recovery_only")
# Cap during a fresh/ongoing shock; later recovery may override the BTC trend.
CRASH_CAP=(1.,.5,.25,0.)
RECOVERY_CAP=(0.,.10,.25,.50,1.)

def states(tier,recovery,breadth,first):
    """Stage 0 crisis; 1/2/3/4 staged recovery; -1 normal.
    Renewed shock always resets recovery. Broad negative day steps down.
    Thirty quiet days expires the overlay, without assuming a recovery."""
    n=len(tier);stage=np.full(n,-1,int);severity=np.zeros(n,int);quiet=0;level=0;s=0
    for i in range(first,n):
        if tier[i]>0:
            level=max(level,int(tier[i]));quiet=0;s=0
        elif level:
            quiet+=1
            if quiet>=30 or s==4 and quiet>=10:
                level=0;s=0
            elif np.isfinite(breadth[i]) and breadth[i]>=.6 and not recovery["positive_day"][i]:
                s=max(0,s-1)
            else:
                # Only one step each day; progressively stronger evidence.
                if s==0 and recovery["positive_day"][i]:s=1
                elif s==1 and quiet>=3 and recovery["positive3"][i]:s=2
                elif s==2 and quiet>=5 and recovery["stable_breadth"][i] and recovery["btc_confirm"][i]:s=3
                elif s==3 and quiet>=7 and recovery["cooling_vol"][i] and recovery["btc_confirm"][i]:s=4
        if level:stage[i]=s;severity[i]=level
    return stage,severity

def policy(stage,severity,gate,mode):
    if stage<0:return (0.,0.) if mode=="recovery_only" else (1. if gate else 0.,1.)
    cap=CRASH_CAP[severity] if stage==0 else RECOVERY_CAP[stage]
    # Mini/moderate may retain some ordinary BTC exposure during the shock.
    # All modes veto new alt entries during the active decline.
    if mode=="recovery_only":return (cap if stage>0 else 0.,0.)
    if mode=="guard":return (cap if gate else 0.,0. if stage==0 else cap)
    # Progressive BTC recovery can invest even while EMA65 is still OFF.
    return (cap if gate or stage>0 else 0.,0. if stage==0 else cap)

def simulate(args,gate,stage,severity,start,end,mode,fee=FEE,trace=False):
    op,events,score,forced,btc=args
    m=op.shape[1];qty=np.zeros(m);marks=np.zeros(m);stale=np.zeros(m,int);due=np.full(m,-1,int)
    basis=np.zeros(m);pnl=np.zeros(m);cash=1000.;fees=slip=0.;trades=alt_buys=0;blocked=0;curve=[];weights=[];log=[];prev=None
    # Cap is enforced at transitions and purchases, not rebalanced every day.
    for i in range(start,end+1):
        px=op[i];quoted=np.isfinite(px)&(px>0);held=qty>0
        marks[held&quoted]=px[held&quoted];stale[held&quoted]=0;stale[held&~quoted]+=1
        def val():return qty*np.where(stale<=3,marks,0.)
        def sell(j,q):
            nonlocal cash,fees,slip,trades,blocked
            q=min(qty[j],q);gross=q*px[j];proceeds=gross*(1-SLIP)
            if proceeds<MINIMUM:
                if q>1e-12:blocked+=1
                return
            cost=proceeds*fee;net=proceeds-cost;part=basis[j]*q/qty[j]
            cash+=net;fees+=cost;slip+=gross-proceeds;trades+=1;pnl[j]+=net-part
            qty[j]-=q;basis[j]-=part
            if qty[j]<=1e-12:qty[j]=basis[j]=0.;due[j]=-1
            if trace:log.append([i,int(j),"sell",float(net),int(stage[i]),int(severity[i])])
        def buy(j,stake):
            nonlocal cash,fees,slip,trades,alt_buys
            stake=min(cash,stake);gross=stake/(1+fee)
            if gross<MINIMUM:return False
            q=gross/(px[j]*(1+SLIP));cost=gross*fee
            cash-=gross+cost;qty[j]+=q;basis[j]+=gross+cost;marks[j]=px[j];stale[j]=0
            fees+=cost;slip+=gross-q*px[j];trades+=1
            if j!=btc:due[j]=i+3;alt_buys+=1
            if trace:log.append([i,int(j),"buy",float(stake),int(stage[i]),int(severity[i])])
            return True
        # Original scheduled exit and known delisting; no fake sale on missing quotes.
        for j in np.flatnonzero(held&quoted&(due>=0)&((due<=i)|forced[i])):sell(j,qty[j])
        if i<end:
            bt,alt=policy(int(stage[i]),int(severity[i]),bool(gate[i]),mode)
            # When BTC target is nonzero it has priority, as in original hybrid.
            # Combined exposure cap is the larger sleeve ceiling, not their sum.
            cap=max(bt,alt)
            # At normal state alt may use all cash; with BTC gate ON there is
            # no new alt allocation unless cash is left (normally none).
            key=(int(stage[i]),int(severity[i]),bool(gate[i]),bt,alt)
            changed=key!=prev
            # Veto new alt buys in decline; cap existing alt risk on transition.
            if changed:
                for j in np.flatnonzero((qty>0)&quoted&(np.arange(m)!=btc)):
                    v=val();eq=cash+v.sum();altval=v.sum()-v[btc]
                    if altval>alt*eq+MINIMUM or (alt==0 and qty[j]>0):sell(j,qty[j])
            v=val();eq=cash+v.sum();altval=v.sum()-v[btc]
            target=max(0.,min(bt*eq,cap*eq-altval))
            if quoted[btc]:
                # A lower risk ceiling triggers reduction, including on relapse.
                if qty[btc]>0 and (bt==0 or changed and v[btc]>target+MINIMUM):
                    sell(btc,qty[btc] if bt==0 else (v[btc]-target)/px[btc])
                v=val();eq=cash+v.sum();altval=v.sum()-v[btc]
                target=max(0.,min(bt*eq,cap*eq-altval))
                # Refill on state transitions or newly freed alt cash. No routine
                # small drift rebalance: buy only on changed state/alt exit or
                # zero BTC holdings with available cash.
                if bt>0 and (changed or (held&(qty==0)&(np.arange(m)!=btc)).any() or qty[btc]==0):
                    buy(btc,max(0.,target-v[btc])*(1+fee)*(1+SLIP))
            if alt>0 and i+3<=end and mode!="recovery_only":
                ok=events[i]&quoted&~forced[i]&(qty==0)&~held;ok[btc]=False
                ids=np.flatnonzero(ok);ids=ids[np.lexsort((ids,-score[i,ids]))]
                slots=10-int(np.count_nonzero(qty)-int(qty[btc]>0))
                v=val();eq=cash+v.sum();stake=.1*eq
                for j in ids[:max(0,slots)]:
                    v=val();eq=cash+v.sum()
                    room=min(alt*eq-(v.sum()-v[btc]),cap*eq-v.sum())
                    if not buy(j,min(stake,max(0.,room))):break
            prev=key
        v=val();eq=float(cash+v.sum());curve.append(eq)
        weights.append([v[btc]/eq if eq>0 else 0.,(v.sum()-v[btc])/eq if eq>0 else 0.])
        assert cash>=-1e-7 and np.count_nonzero(qty)-int(qty[btc]>0)<=10
    pnl+=val()-basis
    assert abs(pnl.sum()-(curve[-1]-1000))<1e-6*max(1000,curve[-1])
    return {"curve":np.array(curve),"weights":np.array(weights),"fees":fees,"slippage":slip,"trades":trades,"alt_buys":alt_buys,"btc_pnl":float(pnl[btc]),"alt_pnl":float(pnl.sum()-pnl[btc]),"blocked":blocked,"log":log}

def execute(args,gate,stage,severity,i,j,name,fee=FEE,trace=False):
    if name in ("guard","progressive","recovery_only"):
        return simulate(args,gate,stage,severity,i,j,name,fee,trace)
    return run(*args,gate,i,j,name,fee=fee,trace=trace)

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
    events=rising(active)&np.isfinite(op)&(op>0)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    first=d["di"]["2020-03-07"];events[:first]=False
    gate=gates(close)["asym5_2"][:,btc];z,drop,breadth,recovery,_=measures(close,d["eligible"],btc)
    tier=classify(z,drop,breadth)["any"];stage,severity=states(tier,recovery,breadth[1],d["di"]["2020-05-01"])
    full=(op,events,-x["shock"],forced,btc);args=compact(*full)
    # Compact representation preserves exact original baseline.
    np.testing.assert_allclose(run(*full,gate,first,last,"dynamic")["curve"],run(*args,gate,first,last,"dynamic")["curve"],rtol=1e-10,atol=1e-8)
    periods=[]
    ranges=[("all",first,last),("2020-22",first,d["di"]["2022-12-31"]),("2023-26",d["di"]["2023-01-01"],last)]
    for y in range(2020,2027):
        ranges.append((str(y),max(first,d["di"][str(y)+"-01-01"]),d["di"][str(y+1)+"-01-01"] if y<2026 else last))
    for label,i,j in ranges:
        rows=[]
        for name in NAMES:
            r=execute(args,gate,stage,severity,i,j,name)
            stress=execute(args,gate,stage,severity,i,j,name,.008)
            cv=r.pop("curve");w=r.pop("weights");r.pop("log")
            final,dd=metrics(cv)
            r.update(name=name,final=final,dd=dd,stress=float(stress["curve"][-1]),btc_weight=float(w[:,0].mean()),alt_weight=float(w[:,1].mean()),curve=cv.tolist())
            rows.append(r)
        periods.append({"label":label,"start":dates[i],"end":dates[j],"rows":rows})
        print("GUARD PORTFOLIO",label,json.dumps([{k:v for k,v in r.items() if k!="curve"} for r in rows]),flush=True)
    # All 90 and 365 day starts; original engine horizon convention retained.
    horizons=[]
    names=("dynamic","guard","progressive","btc_ema","recovery_only")
    for h in (90,365):
        windows=[]
        for i in range(first,last-h+1):
            vals={name:metrics(execute(args,gate,stage,severity,i,i+h,name)["curve"]) for name in names}
            windows.append({"start":dates[i],"end":dates[i+h],"values":{k:list(v) for k,v in vals.items()}})
        cohorts={}
        for label in ("all","2020-22","2023-26"):
            rr=[r for r in windows if label=="all" or (r["start"]<"2023-01-01" if label=="2020-22" else r["start"]>="2023-01-01")]
            vals={k:[r["values"][k] for r in rr] for k in names}
            cohorts[label]={"n":len(rr),"stats":{k:summarize(v) for k,v in vals.items()},"pairs":{k:paired(vals[k],vals["dynamic"]) for k in names if k!="dynamic"}}
            print("GUARD ROLLING",h,label,json.dumps(cohorts[label]),flush=True)
        horizons.append({"horizon":h,"cohorts":cohorts,"windows":windows})
    counts={str(y):{str(k):int(np.sum((np.array([x[:4]==str(y) for x in dates]))&(stage==k))) for k in range(-1,5)} for y in range(2020,2027)}
    save_json(SITE/"crisis-guard.json",{"periods":periods,"horizons":horizons,"states":counts,"daily":[{"date":d,"tier":int(a),"stage":int(b),"severity":int(c)} for d,a,b,c in zip(dates,tier,stage,severity)],"sources":sources+meta["sources"],"methodology":"2020-03-07 to 2026-12-02 continuous and annual reset comparisons. Crisis overlay starts May 2020 (warmup). Original hybrid comparator continuous across 2023 boundary; no artificial restart or May 2023 blackout. Multiscale tiers unchanged. Active shock caps 50/25/0% at mini/moderate/severe, no new alt buys. Quiet recovery steps 10/25/50/100% on increasingly strong confirmation, one step per day; broad negative day steps back, renewed crisis resets. Overlay ends after 30 quiet days or full recovery +10 quiet days. Guard preserves BTC EMA gate; progressive may buy BTC despite EMA off during confirmed recovery. Recovery-only BTC, cash otherwise. BTC priority, combined ceiling max BTC/alt cap, trim on transitions not daily rebalancing, actual fees 0.4% (stress 0.8%) and slippage 0.1%. Alt same original 3-day signal, risk reduction can exit early. Missing quotes no invented fills. Caps may drift or be blocked. Annual windows reset capital; rolling windows overlap, no holdout, thresholds experimental and no refit. No news or new source data; incomplete delisting ledger."})
    print("GUARD VERIFIED",len(periods)*len(NAMES),"comparisons",sum(len(r["windows"]) for r in horizons),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
