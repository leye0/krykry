"""Read-only live venue discovery and frozen historical sensitivity."""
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


from .paper import kraken,book,binance,sweep
from .settings import STABLE
import urllib.request,urllib.parse,math
from datetime import datetime,timezone

def ndax(path,params):
    if path not in ("GetInstruments","GetL2Snapshot"):raise ValueError("public only")
    url="https://api.ndax.io:8443/AP/"+path+"?"+urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"KryKry-audit/1.0"}),timeout=25) as r:return json.load(r)

def alias(s):return {"XBT":"BTC","XDG":"DOGE"}.get(s,s)
def valid(s):return s.isalnum() and s not in STABLE and s not in ("USD","CAD","EUR","AUD","GBP","JPY","CHF","XAUT","PAXG")
def discover():
    markets={};probe={"timestamp":datetime.now(timezone.utc).isoformat(),"errors":{},"venues":{}}
    listed={x["baseAsset"] for x in binance("exchangeInfo")["symbols"] if x.get("quoteAsset")=="USDT" and x.get("status")=="TRADING"}
    for quote in ("CAD","USD"):
        key="kraken_"+quote.lower()
        try:
            raw=kraken("AssetPairs",{"country_code":"CA","aclass_base":"currency"})
            pairs={alias(a["wsname"].split("/")[0]):a for a in raw.values() if a.get("status")=="online" and a.get("wsname","").endswith("/"+quote)}
            names=sorted(s for s in pairs if valid(s) and s in listed)
            if "BTC" not in names:raise ValueError("BTC unavailable")
            markets[key]={s+"USDT" for s in names}
            info={"assets":names,"count":len(names),"fee":.008,"sample_books":{}}
            for s in ("BTC","ETH","SOL"):
                if s in names:
                    try:
                        b=book({"name":pairs[s]["altname"]})
                        info["sample_books"][s]={"bid":b["bids"][0][0],"ask":b["asks"][0][0],"spread_bps":10000*(b["asks"][0][0]-b["bids"][0][0])/((b["asks"][0][0]+b["bids"][0][0])/2)}
                    except Exception as exc:info["sample_books"][s]={"error":str(exc)}
            probe["venues"][key]=info
        except Exception as exc:probe["errors"][key]=str(exc)
    try:
        raw=ndax("GetInstruments",{"OMSId":1})
        if not isinstance(raw,list):raise ValueError("unexpected instruments schema")
        pairs={}
        for a in raw:
            x={k.lower():v for k,v in a.items()}
            s=alias(str(x.get("product1symbol","")))
            if x.get("product2symbol")=="CAD" and x.get("sessionstatus") in (1,"Running","Open","Trading") and valid(s) and s in listed:pairs[s]=x
        if "BTC" not in pairs:raise ValueError("No confirmed open BTC/CAD instrument; statuses "+str(sorted({str(a.get("SessionStatus",a.get("sessionStatus"))) for a in raw})))
        names=sorted(pairs)
        markets["ndax_cad"]={s+"USDT" for s in names}
        info={"assets":names,"count":len(names),"fee":.002,"sample_books":{}}
        for s in ("BTC","ETH","SOL"):
            if s not in pairs:continue
            try:
                rows=ndax("GetL2Snapshot",{"OMSId":1,"InstrumentId":pairs[s]["instrumentid"],"Depth":50})
                # AlphaPoint: price index 6, quantity 8, side 9 (0 buy / 1 sell).
                bid=max(float(r[6]) for r in rows if r[9]==0 and float(r[8])>0);ask=min(float(r[6]) for r in rows if r[9]==1 and float(r[8])>0)
                if not 0<bid<ask:raise ValueError("crossed/invalid")
                info["sample_books"][s]={"bid":bid,"ask":ask,"spread_bps":10000*(ask-bid)/((ask+bid)/2)}
            except Exception as exc:info["sample_books"][s]={"error":str(exc)}
        probe["venues"]["ndax_cad"]=info
    except Exception as exc:probe["errors"]["ndax_cad"]=str(exc)
    print("VENUE DISCOVERY",json.dumps(probe),flush=True)
    if not markets:raise RuntimeError("no verified venue catalog")
    return markets,probe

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
    markets,probe=discover()
    for name,allowed in markets.items():
        ev=restrict(events,d["symbols"],allowed)
        args=compact(op,ev,-x["shock"],forced,btc)
        variants[name+"_fee4"]=(args,.004,"dynamic")
        variants[name+"_fee8"]=(args,.008,"dynamic")
        if name=="ndax_cad":variants[name+"_fee2"]=(args,.002,"dynamic")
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
        print("VENUE PORTFOLIO",label,json.dumps([{k:v for k,v in r.items() if k!="curve"} for r in rows]),flush=True)

    save_json(SITE/"venue-audit.json",{"periods":periods,"probe":probe,"horizons":[],"methodology":"Current Canada Kraken CAD/USD and NDAX CAD online spot catalogs intersected with current Binance signal pairs. Historical sensitivity projects today's catalog backward; no historical venue fill/availability, no FX or spread assumptions beyond original 0.1% slippage, no new historical data acquisition. USD quote requires explicit conversion accounting before live paper adoption. Public GET only. NDAX fee 0.2% per side, Kraken 0.8%; sample current spreads not representative. No paper wallet changes."})
    print("VENUE VERIFIED",len(periods)*len(variants),"comparisons",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
