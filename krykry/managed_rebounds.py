"""Manage the life of original rebound positions, without refitting entry signals."""
import json,time
from datetime import date
import numpy as np
from .settings import DATA,SITE
from .early_hybrid import load as load_early
from .multiyear import merge_market
from .formulas import make_data,save_json,lag,roll
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising
from .crisis_cycles import measures,classify
from .crisis_light import policies,capped_engine
from .shock_hybrid import run
from .hybrid_rolling import compact,metrics,summarize,paired
from .seeds import FEE,SLIP,MINIMUM

NAMES=("btc_ema","dynamic","context_exit","stop5","convergent","staged","extend","stop_extend")

def managed_engine(op,events,score,forced,btc,btc_gate,start,end,capital=1000.,mode="dynamic",fee=FEE,trace=False,prior=None,breadth=None,policy="none"):
    """BTC priority in dynamic mode. No sale of a rebound to fund BTC.
    Fixed-mode sleeves are separate wallets. Entry stakes are 10% of wallet equity.
    Sell at the third subsequent open, or first executable open if missing/dust.
    """
    m=op.shape[1];cash=float(capital);qty=np.zeros(m);marks=np.zeros(m);stale=np.zeros(m,int)
    basis=np.zeros(m);due=np.full(m,-1,int);fees=slip=0.;pnl=np.zeros(m)
    buys=sells=alt_buys=alt_sells=missed=blocked=0;curves=[];weights=[];log=[]
    entry=np.zeros(m);opened=np.full(m,-1,int);peak=np.zeros(m);budget=np.zeros(m);added=np.zeros(m,bool);extended=np.zeros(m,bool)
    early=extensions=adds=0
    stop=policy in ("stop5","stop_extend")
    conditional=policy=="convergent"
    extend=policy in ("extend","stop_extend")
    staged=policy=="staged"
    if policy!="none" and (prior is None or breadth is None):raise ValueError("missing causal observations")
    for i in range(start,end+1):
        px=op[i];quoted=np.isfinite(px)&(px>0);held=qty>0
        marks[held&quoted]=px[held&quoted];stale[held&quoted]=0;stale[held&~quoted]+=1
        def values():return qty*np.where(stale<=3,marks,0.)
        def sell(j):
            nonlocal cash,fees,slip,sells,alt_sells,blocked
            gross=qty[j]*px[j];proceeds=gross*(1-SLIP)
            if proceeds<MINIMUM:blocked+=1;return
            cost=proceeds*fee;net=proceeds-cost;cash+=net;fees+=cost;slip+=gross-proceeds
            pnl[j]+=net-basis[j];sells+=1;alt_sells+=int(j!=btc)
            if trace:log.append([i,int(j),"sell",float(net),int(due[j])])
            qty[j]=basis[j]=0.;due[j]=-1;entry[j]=peak[j]=budget[j]=0.;opened[j]=-1;added[j]=extended[j]=False
        def buy(j,stake,topup=False):
            nonlocal cash,fees,slip,buys,alt_buys
            stake=min(cash,stake);gross=stake/(1+fee)
            if gross<MINIMUM:return False
            q=gross/(px[j]*(1+SLIP));cost=gross*fee
            cash-=gross+cost;qty[j]+=q;basis[j]+=gross+cost
            marks[j]=px[j];stale[j]=0;fees+=cost;slip+=gross-q*px[j]
            buys+=1;alt_buys+=int(j!=btc and not topup)
            if j!=btc and not topup:
                due[j]=i+3;entry[j]=peak[j]=px[j];opened[j]=i;added[j]=extended[j]=False
                budget[j]=stake*2 if staged else stake
            if trace:log.append([i,int(j),"buy",float(stake),int(due[j])])
            return True
        if policy!="none":
            for j in np.flatnonzero(held&(due>=0)):
                c=prior[i,j]
                if not np.isfinite(c) or c<=0:continue
                peak[j]=max(peak[j],c)
                loss=c/entry[j]-1;age=i-opened[j]
                # A failed stop remains due until a real executable quote exists.
                if due[j]>i and ((stop and loss<=-.05) or
                                 (conditional and loss<=-.03 and breadth[i]>=.6 and
                                  i>0 and np.isfinite(prior[i-1,j]) and c<prior[i-1,j]) or
                                 (extended[j] and c<=peak[j]*.95)):
                    due[j]=i;early+=1
                elif extend and not extended[j] and age==3 and due[j]==i and i<end and not forced[i,j] and loss>=.08 and i>0 and np.isfinite(prior[i-1,j]) and c>prior[i-1,j]:
                    due[j]=min(opened[j]+7,end);extended[j]=True;extensions+=1
        sell_mask=held&((due>=0)&((due<=i)|forced[i]))
        sell_mask[btc]=i<end and held[btc] and not btc_gate[i]
        for j in np.flatnonzero(sell_mask&quoted):sell(j)
        if i<end:
            # BTC may absorb newly released cash; no daily target rebalancing.
            if mode in ("btc","dynamic") and btc_gate[i] and quoted[btc] and cash>=MINIMUM*(1+fee):
                if mode=="dynamic" or qty[btc]==0:buy(btc,cash)
            if staged and not btc_gate[i]:
                for j in np.flatnonzero(held&(qty>0)&quoted&~forced[i]&(due>i)&~added):
                    if j==btc or i-opened[j]>2:continue
                    if np.isfinite(prior[i,j]) and prior[i,j]>=entry[j]*1.02:
                        if buy(j,max(0.,budget[j]-basis[j]),topup=True):added[j]=True;adds+=1
            if mode in ("alt","dynamic") and i+3<=end:
                ok=events[i]&quoted&~forced[i]&(qty==0)&~held
                ok[btc]=False
                ids=np.flatnonzero(ok);ids=ids[np.lexsort((ids,-score[i,ids]))]
                slots=10-int(np.count_nonzero(qty)-int(qty[btc]>0))
                stake=(cash+values().sum())*(.05 if staged else .1)
                for j in ids[:max(0,slots)]:
                    if not buy(j,stake):break
                missed+=int(np.count_nonzero(events[i])-sum(1 for j in ids if due[j]==i+3))
        v=values();eq=float(cash+v.sum());curves.append(eq)
        weights.append([v[btc]/eq if eq>0 else 0.,(v.sum()-v[btc])/eq if eq>0 else 0.])
        assert cash>=-1e-7 and np.count_nonzero(qty)-int(qty[btc]>0)<=10
    v=values();pnl+=v-basis
    assert abs(float(pnl.sum())-(curves[-1]-capital))<1e-6*max(1,capital)
    return {"curve":np.asarray(curves),"weights":np.array(weights),"fees":fees,"slippage":slip,"trades":buys+sells,"alt_buys":alt_buys,"alt_sells":alt_sells,"missed":missed,"blocked":blocked,"btc_pnl":float(pnl[btc]),"alt_pnl":float(pnl.sum()-pnl[btc]),"log":log,"early":early,"extensions":extensions,"adds":adds}


def execute(p,gate,i,j,name,fee=FEE):
    args,prior,broad,ctx,cap=p
    if name in ("btc_ema","dynamic"):return run(*args,gate,i,j,name,fee=fee)
    if name=="context_exit":return capped_engine(*ctx,gate,i,j,fee=fee,alt_cap=cap)
    return managed_engine(*args,gate,i,j,fee=fee,prior=prior,breadth=broad,policy=name)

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
    keep=events.any(axis=0);keep[btc]=True
    args=compact(op,events,-x["shock"],forced,btc)
    prior=lag(close,1)[:,keep]
    # One-day loss breadth, from previous close to previous close only.
    r=lag(np.log(np.where(close>0,close,np.nan))-lag(np.log(np.where(close>0,close,np.nan)),1),1)
    valid=e&np.isfinite(r)
    broad=(valid&(r<0)).sum(axis=1)/np.maximum(1,valid.sum(axis=1))
    baseline=run(*args,gate,first,last,"dynamic")
    assert abs(baseline["curve"][-1]-14862.453480131544)<1e-5
    np.testing.assert_allclose(baseline["curve"],managed_engine(*args,gate,first,last,policy="none")["curve"],rtol=1e-12,atol=1e-8)
    # Compare previous best protection with identical data and periods.
    z,drop,breadth,recovery,_=measures(close,d["eligible"],btc)
    tier=classify(z,drop,breadth)["any"];start_guard=d["di"]["2020-05-01"];tier[:start_guard]=0
    bc=close[:,btc:btc+1];bull=lag(bc,1)[:,0]>lag(roll(bc,120),1)[:,0]
    light=policies(tier,bull,recovery,start_guard)
    ctx=(args[0],args[1],args[2],args[3]|light["emergency"][:,None],args[4])
    p=(args,prior,broad,ctx,light["context_cap"])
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
        print("MANAGED PORTFOLIO",label,json.dumps([{k:v for k,v in r.items() if k!="curve"} for r in rows]),flush=True)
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
            print("MANAGED ROLLING",h,label,json.dumps(cohorts[label]),flush=True)
        horizons.append({"horizon":h,"cohorts":cohorts,"windows":windows})
    save_json(SITE/"managed-rebounds.json",{"periods":periods,"horizons":horizons,"sources":sources+meta["sources"],"methodology":"Frozen 2020-03-07 through 2026-12-02, same original signal, BTC EMA65, fees, slippage and priority; no-cap/no-management equivalence asserted. Stop5 exits after a completed close at least 5% below entry open; convergent exits after >=3% loss plus negative latest daily return and >=60% negative market breadth. Decisions at next open (not guaranteed stop price). Extend: at original third-day exit, if previous close >=8% above entry and rising, continue up to day 7 with 5% trailing stop from observed closes or entry. Stop_extend combines stop5 and extend. Staged: 5% equity initially, add remaining original 5% target if previous close >=2% above initial entry within first two days, only if BTC gate off and cash available, no reset of due date. All keep original signals, ranking, max ten alt positions, known delisting and execution feasibility. Early sales retry on missing quotes/minimum constraints; no intraday bars assumed. Terminal extensions truncated to known evaluation horizon; base original convention no new entries beyond 3-day endpoint. 90d weekly starts, 365d all daily starts, clean era cohorts. Stress 0.8% fee vs standard 0.4% per side; 0.1% slippage. Retrospective hypotheses not independent holdout; overlapping windows, incomplete delist ledger, no news. No provider downloads."})
    print("MANAGED VERIFIED",len(periods)*len(NAMES),"comparisons",sum(len(r["windows"]) for r in horizons),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
