"""Fixed BTC trend + three-day shock sleeves, chronological, no leverage."""
import json,time
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market
from .formulas import make_data,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising,forward
from .seeds import FEE,SLIP,MINIMUM
from .trend_positions import PHASES

def engine(op,events,score,forced,btc,btc_gate,start,end,capital=1000.,mode="dynamic",fee=FEE,trace=False):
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
                    if not buy(j,stake):break
                missed+=int(np.count_nonzero(events[i])-sum(1 for j in ids if due[j]==i+3))
        v=values();eq=float(cash+v.sum());curves.append(eq)
        weights.append([v[btc]/eq if eq>0 else 0.,(v.sum()-v[btc])/eq if eq>0 else 0.])
        assert cash>=-1e-7 and np.count_nonzero(qty)-int(qty[btc]>0)<=10
    v=values();pnl+=v-basis
    assert abs(float(pnl.sum())-(curves[-1]-capital))<1e-6*max(1,capital)
    return {"curve":np.asarray(curves),"weights":np.array(weights),"fees":fees,"slippage":slip,"trades":buys+sells,"alt_buys":alt_buys,"alt_sells":alt_sells,"missed":missed,"blocked":blocked,"btc_pnl":float(pnl[btc]),"alt_pnl":float(pnl.sum()-pnl[btc]),"log":log}

def combine(a,b):
    v=a["curve"]+b["curve"]
    weights=(a["weights"]*a["curve"][:,None]+b["weights"]*b["curve"][:,None])/np.maximum(v[:,None],1e-12)
    return {"curve":v,"weights":weights,"log":[],**{k:a[k]+b[k] for k in ("fees","slippage","trades","alt_buys","alt_sells","missed","blocked","btc_pnl","alt_pnl")}}

def run(op,events,score,forced,btc,gate,i,j,name,fee=FEE,trace=False):
    args=(op,events,score,forced,btc)
    if name in ("btc_hold","btc_ema","cash","shock_only","dynamic"):
        g=np.ones_like(gate) if name=="btc_hold" else gate
        mode={"btc_hold":"btc","btc_ema":"btc","cash":"cash","shock_only":"alt","dynamic":"dynamic"}[name]
        return engine(*args,g,i,j,mode=mode,fee=fee,trace=trace)
    w={"btc80_shock20":.8,"btc50_shock50":.5,"btc20_shock80":.2}[name]
    a=engine(*args,gate,i,j,capital=1000*w,mode="btc",fee=fee)
    b=engine(*args,gate,i,j,capital=1000*(1-w),mode="alt",fee=fee)
    return combine(a,b)

NAMES=("cash","btc_hold","btc_ema","shock_only","btc80_shock20","btc50_shock50","btc20_shock80","dynamic")
def main():
    started=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    d=protect(make_data(market,{},end),"guard");op=d["open"];close=np.full_like(op,np.nan);volume=close.copy();forced=np.zeros(op.shape,bool);btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:
                i=d["di"][day];close[i,j]=v[1];volume[i,j]=v[2]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    e=d["eligible"].copy();e[:,btc]=False;x=features(close,volume,e)
    active=e&(x["a3"]<=np.log(.95))&(x["shock"]<=-2)
    # Preserve EXACT event definition: filter fresh >=2-sigma events, not a
    # fresh crossing of the stricter threshold. Rank severity then symbol.
    events=rising(active)&np.isfinite(op)&(op>0)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    events[:d["di"]["2023-05-01"]]=False
    score=-x["shock"];gate=gates(close)["asym5_2"][:,btc];last=d["di"][str(end)]
    dates=np.array(d["dates"]);ret=forward(op,3);mask=events&(dates>="2025-01-01")[:,None]&(np.arange(len(op))+3<len(op))[:,None]
    y=ret[mask];assert len(y)==90 and np.isfinite(y).all()
    assert abs(100*y.mean()-5.065396783089542)<1e-8
    periods=[]
    for first in (date(2023,3,7),date(2025,1,1),date(2026,1,1)):
        rows=[]
        for name in NAMES:
            phases=[]
            for phase in PHASES:
                a=first+timedelta(days=phase);i=d["di"][str(a)]
                r=run(op,events,score,forced,btc,gate,i,last,name)
                stress=run(op,events,score,forced,btc,gate,i,last,name,fee=.008)
                cv=r.pop("curve");w=r.pop("weights");r.pop("log")
                r.update(final=float(cv[-1]),dd=float(100*np.min(cv/np.maximum.accumulate(np.r_[1000.,cv])[1:]-1)),stress=float(stress["curve"][-1]),btc_weight=float(w[:,0].mean()),alt_weight=float(w[:,1].mean()),phase=phase)
                r["annual"]={};prev=1000.
                for yr in range(a.year,end.year+1):
                    j=d["di"][str(date(yr+1,1,1))] if yr<end.year else last
                    r["annual"][str(yr)]=100*(cv[j-i]/max(prev,1e-12)-1);prev=cv[j-i]
                if phase==0:r["curve"]=cv.tolist()
                phases.append(r)
            row={"name":name,"phases":phases,"worst":min(p["final"] for p in phases)}
            for k in ("final","dd","stress","fees","slippage","trades","alt_buys","alt_sells","missed","blocked","btc_pnl","alt_pnl","btc_weight","alt_weight"):
                row[k]=float(np.median([p[k] for p in phases]))
            row["annual"]={y:float(np.median([p["annual"][y] for p in phases])) for y in phases[0]["annual"]}
            rows.append(row)
        btcrow=next(r for r in rows if r["name"]=="btc_ema")
        if first.year in (2023,2025):
            expected={2023:2486.796146689351,2025:1114.9641741360213}[first.year]
            assert abs(btcrow["phases"][0]["final"]-expected)<1e-5,("BTC control",btcrow["phases"][0]["final"],expected)
        for r in rows:r["paired_btc_gain"]=float(np.median([p["final"]-q["final"] for p,q in zip(r["phases"],btcrow["phases"])]))
        periods.append({"start":str(first),"end":str(end),"rows":rows})
        print("HYBRID SUMMARY",str(first),json.dumps([{k:v for k,v in r.items() if k!="phases"} for r in rows]),flush=True)
    save_json(SITE/"shock-hybrid.json",{"periods":periods,"market":meta,"methodology":"Fixed original 90 validated 2025-26 severe shock events, no BTC alt entries. Filter original fresh 2-sigma events for >=3 sigma, >=5% decline in 3 days, >=20M USDT pre-shock mean daily quote volume. Start alt events May 1 2023, hold exactly 3 calendar days to open (earlier known forced delist exit; missing/dust exit retries). 10 positions max, each 10% wallet equity, severity ranking, no same-day reentry, no leverage. Fixed allocations are separate starting capital sleeves, no rebalancing between sleeves; BTC EMA65 +5/-2 or passive benchmark. Dynamic BTC priority invests available cash while gate on, shock buys from available cash otherwise; held shocks finish before proceeds join BTC. BTC final marked open, due shocks sold at final open; no forced liquidation of remaining positions; no new 3-day entries whose exit exceeds endpoint. 3 start offsets, 0.4% fee and 0.1% slip each side, doubled-fee stress. No source downloads. Historical selected subgroup, no holdout. Annual returns marked on January 1 opens; median metrics may refer to different phases."})
    print("HYBRID VERIFIED",len(periods)*len(NAMES),"comparisons",round(time.monotonic()-started,2),"seconds",flush=True)
if __name__=="__main__":main()
