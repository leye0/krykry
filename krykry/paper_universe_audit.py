"""Counterfactual access and fee audit; not a Kraken historical fill simulation."""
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
from .shock_hybrid import run
from .hybrid_rolling import compact,metrics,summarize,paired

# Exact paper snapshot observed 2026-12-04. XDG is Kraken's DOGE alias.
# Test alias recovery separately, not as a claim that it is already supported.
CAD5={"BTCUSDT","ETHUSDT","SOLUSDT","XRPUSDT","PEPEUSDT"}
CAD_ALIAS=CAD5|{"DOGEUSDT"}
CAD_ALL=CAD_ALIAS|{"XDCUSDT"}

def restrict(events,symbols,allowed):
    return events&np.array([s in allowed for s in symbols])[None,:]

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
    original=compact(op,events,-x["shock"],forced,btc)
    variants={"original":(original,.004,"dynamic"),"original_fee8":(original,.008,"dynamic"),"btc_ema_fee8":(original,.008,"btc_ema")}
    for name,allowed in (("cad5",CAD5),("cad_alias",CAD_ALIAS),("cad_all",CAD_ALL)):
        ev=restrict(events,d["symbols"],allowed)
        args=compact(op,ev,-x["shock"],forced,btc)
        variants[name+"_fee4"]=(args,.004,"dynamic")
        variants[name+"_fee8"]=(args,.008,"dynamic")
        print("ACCESS SIGNALS",name,int(ev.sum()),"of",int(events.sum()),flush=True)
    assert abs(run(*original,gate,first,last,"dynamic")["curve"][-1]-14862.453480131544)<1e-5
    def evaluate(name,i,j):
        args,fee,mode=variants[name]
        return run(*args,gate,i,j,mode,fee=fee)
    ranges=[("all",first,last),("2020-22",first,d["di"]["2022-12-31"]),("2023-26",d["di"]["2023-01-01"],last)]
    for y in range(2020,2027):ranges.append((str(y),max(first,d["di"][str(y)+"-01-01"]),d["di"][str(y+1)+"-01-01"] if y<2026 else last))
    periods=[]
    for label,i,j in ranges:
        rows=[]
        for name in variants:
            r=evaluate(name,i,j);cv=r["curve"];final,dd=metrics(cv)
            rows.append({"name":name,"final":final,"dd":dd,"alt_buys":r["alt_buys"],"alt_pnl":r["alt_pnl"],"btc_pnl":r["btc_pnl"],"fees":r["fees"],"curve":cv.tolist()})
        periods.append({"label":label,"start":dates[i],"end":dates[j],"rows":rows})
        print("ACCESS PORTFOLIO",label,json.dumps([{k:v for k,v in r.items() if k!="curve"} for r in rows]),flush=True)
    windows=[]
    for i in range(first,last-365+1,7):
        vals={k:metrics(evaluate(k,i,i+365)["curve"]) for k in variants}
        windows.append({"start":dates[i],"end":dates[i+365],"values":{k:list(v) for k,v in vals.items()}})
    cohorts={}
    for label in ("all","2020-22","2023-26","2025-26"):
        rr=[r for r in windows if label=="all" or (r["end"]<"2023-01-01" if label=="2020-22" else r["start"]>=("2025-01-01" if label=="2025-26" else "2023-01-01"))]
        vals={k:[r["values"][k] for r in rr] for k in variants}
        cohorts[label]={"n":len(rr),"stats":{k:summarize(v) for k,v in vals.items()}}
        print("ACCESS ROLLING",label,json.dumps(cohorts[label]),flush=True)
    save_json(SITE/"paper-universe-audit.json",{"periods":periods,"horizons":[{"horizon":365,"cohorts":cohorts,"windows":windows}],"methodology":"Sensitivity only: same frozen Binance USDT opening prices, original signals and EMA65, same three-day exits and 0.1% slippage. 0.4% versus 0.8% fee per side. Restrict signals to the five observed available paper assets (BTC ETH SOL XRP PEPE), then hypothetical alias correction DOGE, then XDC if present in frozen Binance data. Current universe projected backwards introduces selection/survivorship bias; not point-in-time Kraken availability, CAD exchange rates, historical spreads or orderbook data. No production changes. Weekly start 365-day windows; original full historical curve final asserted. No external source downloads."})
    print("ACCESS VERIFIED",len(periods)*len(variants),"comparisons",len(windows),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
