"""Low-intervention crisis overlays: isolated concentration caps and short cooldowns."""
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
from .shock_hybrid import run
from .hybrid_rolling import compact,metrics,summarize,paired
from .seeds import FEE,SLIP,MINIMUM

NAMES=("btc_hold","btc_ema","dynamic","alt40","tier_cap","context_cap","context_pause","context_exit")
# Fixed hypotheses, not a parameter grid.
# Caps constrain new alt entries only, never sell existing positions except
# the explicit context_exit ablation. BTC is unchanged except context_pause.
def policies(tier,bull,recovery,first):
    n=len(tier);simple=np.ones(n);context=np.ones(n);pause=np.zeros(n,bool);emergency=np.zeros(n,bool)
    last_severe=-100;last_bear=-100;paused=False
    for i in range(first,n):
        k=int(tier[i]);is_bull=bool(bull[i])
        simple[i]=(1.,.8,.4,0.)[k]
        context[i]=((1.,.8,.5,.2) if is_bull else (1.,.6,.25,0.))[k]
        if k==3:
            last_severe=i
            if not is_bull:last_bear=i;paused=True;emergency[i]=True
        elapsed=i-last_severe
        if 0<elapsed<=3:
            # At most three days of reduced new-entry budget, then return to
            # contemporaneous tier. No multiweek lockout after a minor shock.
            stable=bool(recovery["stable_breadth"][i] and recovery["btc_confirm"][i])
            context[i]=min(context[i],.25 if stable else .10)
        if paused:
            elapsed=i-last_bear
            if elapsed>=7 or (elapsed>=3 and recovery["stable_breadth"][i] and recovery["btc_confirm"][i]):
                paused=False
        pause[i]=paused
    return {"alt40":np.full(n,.4),"tier_cap":simple,"context_cap":context,"pause":pause,"emergency":emergency}

def capped_engine(op,events,score,forced,btc,btc_gate,start,end,capital=1000.,mode="dynamic",fee=FEE,trace=False,alt_cap=None):
    """BTC priority in dynamic mode. No sale of a rebound to fund BTC.
    Fixed-mode sleeves are separate wallets. Entry stakes are 10% of wallet equity.
    Sell at the third subsequent open, or first executable open if missing/dust.
    """
    m=op.shape[1];cash=float(capital);qty=np.zeros(m);marks=np.zeros(m);stale=np.zeros(m,int)
    basis=np.zeros(m);due=np.full(m,-1,int);fees=slip=0.;pnl=np.zeros(m)
    buys=sells=alt_buys=alt_sells=missed=blocked=0;curves=[];weights=[];log=[]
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
            qty[j]=basis[j]=0.;due[j]=-1
        def buy(j,stake):
            nonlocal cash,fees,slip,buys,alt_buys
            stake=min(cash,stake);gross=stake/(1+fee)
            if gross<MINIMUM:return False
            q=gross/(px[j]*(1+SLIP));cost=gross*fee
            cash-=gross+cost;qty[j]+=q;basis[j]+=gross+cost
            marks[j]=px[j];stale[j]=0;fees+=cost;slip+=gross-q*px[j]
            buys+=1;alt_buys+=int(j!=btc)
            if j!=btc:due[j]=i+3
            if trace:log.append([i,int(j),"buy",float(stake),int(due[j])])
            return True
        sell_mask=held&((due>=0)&((due<=i)|forced[i]))
        sell_mask[btc]=i<end and held[btc] and not btc_gate[i]
        for j in np.flatnonzero(sell_mask&quoted):sell(j)
        if i<end:
            # BTC may absorb newly released cash; no daily target rebalancing.
            if mode in ("btc","dynamic") and btc_gate[i] and quoted[btc] and cash>=MINIMUM*(1+fee):
                if mode=="dynamic" or qty[btc]==0:buy(btc,cash)
            if mode in ("alt","dynamic") and i+3<=end:
                ok=events[i]&quoted&~forced[i]&(qty==0)&~held
                ok[btc]=False
                ids=np.flatnonzero(ok);ids=ids[np.lexsort((ids,-score[i,ids]))]
                slots=10-int(np.count_nonzero(qty)-int(qty[btc]>0))
                stake=(cash+values().sum())*.1
                for j in ids[:max(0,slots)]:
                    allowed=stake
                    if alt_cap is not None and alt_cap[i]<1:
                        v=values();eq=cash+v.sum()
                        allowed=min(stake,max(0.,float(alt_cap[i])*eq-(v.sum()-v[btc])))
                    if not buy(j,allowed):break
                missed+=int(np.count_nonzero(events[i])-sum(1 for j in ids if due[j]==i+3))
        v=values();eq=float(cash+v.sum());curves.append(eq)
        weights.append([v[btc]/eq if eq>0 else 0.,(v.sum()-v[btc])/eq if eq>0 else 0.])
        assert cash>=-1e-7 and np.count_nonzero(qty)-int(qty[btc]>0)<=10
    v=values();pnl+=v-basis
    assert abs(float(pnl.sum())-(curves[-1]-capital))<1e-6*max(1,capital)
    return {"curve":np.asarray(curves),"weights":np.array(weights),"fees":fees,"slippage":slip,"trades":buys+sells,"alt_buys":alt_buys,"alt_sells":alt_sells,"missed":missed,"blocked":blocked,"btc_pnl":float(pnl[btc]),"alt_pnl":float(pnl.sum()-pnl[btc]),"log":log}


def execute(args,gate,p,i,j,name,fee=FEE,trace=False):
    if name in ("btc_hold","btc_ema","dynamic"):
        return run(*args,gate,i,j,name,fee=fee,trace=trace)
    op,events,score,forced,btc=args
    cap=p["alt40"] if name=="alt40" else p["tier_cap"] if name=="tier_cap" else p["context_cap"]
    if name=="context_pause":gate=gate&~p["pause"]
    if name=="context_exit":
        # Only severe + structurally bearish days; no permanent delist
        # designation. Existing positions close if quoted on a flagged day.
        forced=forced|p["emergency"][:,None]
    return capped_engine(op,events,score,forced,btc,gate,i,j,fee=fee,trace=trace,alt_cap=cap)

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
    gate=gates(close)["asym5_2"][:,btc]
    z,drop,breadth,recovery,_=measures(close,d["eligible"],btc)
    tier=classify(z,drop,breadth)["any"]
    start_guard=d["di"]["2020-05-01"];tier[:start_guard]=0
    # Independent, slow structural context, not a refit of the BTC EMA65.
    bc=close[:,btc:btc+1];prior=lag(bc,1)[:,0];sma=lag(roll(bc,120),1)[:,0]
    bull=prior>sma
    p=policies(tier,bull,recovery,start_guard)
    full=(op,events,-x["shock"],forced,btc);args=compact(*full)
    baseline=run(*args,gate,first,last,"dynamic")
    assert abs(baseline["curve"][-1]-14862.453480131544)<1e-5
    np.testing.assert_allclose(baseline["curve"],capped_engine(*args,gate,first,last,alt_cap=np.ones(len(op)))["curve"],rtol=1e-12,atol=1e-8)
    ranges=[("all",first,last),("2020-22",first,d["di"]["2022-12-31"]),("2023-26",d["di"]["2023-01-01"],last)]
    for y in range(2020,2027):ranges.append((str(y),max(first,d["di"][str(y)+"-01-01"]),d["di"][str(y+1)+"-01-01"] if y<2026 else last))
    periods=[]
    for label,i,j in ranges:
        rows=[]
        for name in NAMES:
            r=execute(args,gate,p,i,j,name)
            stress=execute(args,gate,p,i,j,name,.008)
            cv=r.pop("curve");w=r.pop("weights");r.pop("log")
            final,dd=metrics(cv)
            r.update(name=name,final=final,dd=dd,stress=float(stress["curve"][-1]),btc_weight=float(w[:,0].mean()),alt_weight=float(w[:,1].mean()),curve=cv.tolist())
            rows.append(r)
        periods.append({"label":label,"start":dates[i],"end":dates[j],"rows":rows})
        print("LIGHT PORTFOLIO",label,json.dumps([{k:v for k,v in r.items() if k!="curve"} for r in rows]),flush=True)
    # Same 90/365-day start windows as prior overlay, plus clean era cohorts.
    horizons=[];names=tuple(n for n in NAMES if n!="btc_hold")
    for h in (90,365):
        windows=[]
        for i in range(first,last-h+1):
            vals={name:metrics(execute(args,gate,p,i,i+h,name)["curve"]) for name in names}
            windows.append({"start":dates[i],"end":dates[i+h],"values":{k:list(v) for k,v in vals.items()}})
        cohorts={}
        for label in ("all","2020-22","2023-26"):
            rr=[r for r in windows if label=="all" or (r["end"]<"2023-01-01" if label=="2020-22" else r["start"]>="2023-01-01")]
            vals={k:[r["values"][k] for r in rr] for k in names}
            cohorts[label]={"n":len(rr),"stats":{k:summarize(v) for k,v in vals.items()},"pairs":{k:paired(vals[k],vals["dynamic"]) for k in names if k!="dynamic"}}
            print("LIGHT ROLLING",h,label,json.dumps(cohorts[label]),flush=True)
        horizons.append({"horizon":h,"cohorts":cohorts,"windows":windows})
    counts={name:int(np.sum(v<1)) for name,v in p.items() if name in ("alt40","tier_cap","context_cap")}
    counts.update(pause=int(p["pause"].sum()),emergency=int(p["emergency"].sum()))
    print("LIGHT DAYS",json.dumps(counts),flush=True)
    save_json(SITE/"crisis-light.json",{"periods":periods,"horizons":horizons,"days":counts,"sources":sources+meta["sources"],"methodology":"Frozen hybrid continuous baseline reproduced exactly (14862.45348). Capped engine derived from original, no-cap equivalence verified. Prior close only, same severe liquid 3-day entry signals, original BTC EMA65 +5/-2, fees and slippage unchanged. Alt40 always caps total alt exposure at new entries to 40% of equity. Tier cap 80/40/0% for mini/moderate/severe; contextual caps 80/50/20% when BTC prior close above its lagged SMA120, 60/25/0% otherwise. For 3 days after severe shock, contextual cap additionally 10% or 25% if stable breadth and BTC confirmation. No other intervention. Context_pause adds BTC gate suspension after severe bearish shock until >=3 days with both confirmations or 7 days; never overrides EMA to buy early. Context_exit instead exits quoted held alts on severe bearish days. Caps at entry only, market drift allowed, never trim normal holdings. All other exits unchanged. Crisis starts May 2020 due warmup. 90/365d rolling windows, earlier cohort fully ends before 2023; later starts 2023 or later. Overlapping windows, retrospective exploratory hypotheses, no holdout. No news, incomplete delisting ledger. No provider downloads."})
    print("LIGHT VERIFIED",len(periods)*len(NAMES),"comparisons",sum(len(r["windows"]) for r in horizons),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
