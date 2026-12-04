"""Synchronized, prospective paper experiment. No signing or order endpoints."""
import json, math, urllib.request
from datetime import datetime, timezone, date, timedelta
from pathlib import Path
from . import paper, ndax_public as ndax
from .storage import atomic_json

STATE=Path("site/venue-comparison.json")
CACHE=Path("site/venue-comparison-candles.json")
FEE=.00045
HOUR=3600000
NAMES=("ndax_1x","hyperliquid_1x","hyperliquid_2x")

def positive(x):
    x=float(x)
    if not math.isfinite(x) or x<=0: raise ValueError("invalid positive number")
    return x

def info(kind, **params):
    if kind not in ("metaAndAssetCtxs","l2Book","fundingHistory","candleSnapshot"):
        raise ValueError("read-only info endpoint allowlist")
    req=urllib.request.Request("https://api.hyperliquid.xyz/info",
        data=json.dumps({"type":kind,**params}).encode(),
        headers={"Content-Type":"application/json","User-Agent":"KryKry-paper/3"})
    with urllib.request.urlopen(req,timeout=25) as resp: return json.load(resp)

def fx():
    url="https://www.bankofcanada.ca/valet/observations/FXUSDCAD/json?recent=5"
    with urllib.request.urlopen(url,timeout=25) as resp: rows=json.load(resp)["observations"]
    row=max((x for x in rows if x.get("FXUSDCAD",{}).get("v")),key=lambda x:x["d"])
    age=(paper.now().date()-date.fromisoformat(row["d"])).days
    if not 0<=age<=7: raise ValueError("stale FX rate")
    return {"cad_per_usdc_proxy":positive(row["FXUSDCAD"]["v"]),"date":row["d"]}

def catalog(raw):
    meta,ctx=raw
    if len(meta["universe"])!=len(ctx): raise ValueError("metadata mismatch")
    out={}
    for a,c in zip(meta["universe"],ctx):
        s=a["name"]
        # Exact base-symbol match only; no k-token or wrapped aliases guessed.
        if not s.isalnum() or a.get("isDelisted") or int(a["maxLeverage"])<2: continue
        n=int(a["szDecimals"])
        if not 0<=n<=8 or s in out: raise ValueError("bad or duplicate contract")
        out[s]={"decimals":n,"max_leverage":int(a["maxLeverage"]),
                "mark":positive(c["markPx"]),"maintenance":.5/int(a["maxLeverage"])}
    if "BTC" not in out: raise ValueError("missing BTC")
    return out

def book(s, raw):
    if raw["coin"]!=s or len(raw["levels"])!=2: raise ValueError("wrong book")
    out={"observed_ms":int(raw["time"])}
    for key,rows in zip(("bids","asks"),raw["levels"]):
        levels=[[positive(x["px"]),positive(x["sz"])] for x in rows]
        if not levels or len({x[0] for x in levels})!=len(levels): raise ValueError("invalid depth")
        out[key]=sorted(levels,reverse=key=="bids")
    if out["bids"][0][0]>=out["asks"][0][0]: raise ValueError("crossed depth")
    return out

def wallet(initial):
    return {"cash":initial,"positions":{},"trades":[],"history":[],"fees":0.,
            "funding_paid":0.,"liquidations":0}

def value(w,books):
    total=w["cash"]
    for s,p in w["positions"].items():
        q,c=paper.sweep(books[s]["bids"],qty=p["qty"])
        if q+1e-10<p["qty"]: raise ValueError("insufficient mark depth "+s)
        total+=max(0.,p["margin"]+c*(1-FEE)-p["entry_notional"])
    return total

def trade(w,s,b,pair,side,stake,lev,day,due=None):
    p=w["positions"].get(s)
    if side=="buy":
        stake=min(stake,w["cash"])
        target=stake/(1/lev+FEE)
        q,c=paper.sweep(b["asks"],budget=target)
        if c<target-1e-7:return False
        q=paper.rounded(q,pair["decimals"])
        n,c=paper.sweep(b["asks"],qty=q)
        if q<=0 or n+1e-10<q or c<10:return False
        fee=c*FEE; margin=c/lev
        if w["cash"]+1e-8<margin+fee:return False
        w["cash"]-=margin+fee
        if p:
            p["qty"]+=q;p["entry_notional"]+=c;p["margin"]+=margin
            p["checked_ms"]=b["observed_ms"]
        else:
            w["positions"][s]={"qty":q,"entry_notional":c,"margin":margin,
                "due":due,"checked_ms":b["observed_ms"]}
        pnl=None
    else:
        if not p:return False
        q=p["qty"];n,c=paper.sweep(b["bids"],qty=q)
        # Entire-position reduce-only simulated close, including dust.
        if n+1e-10<q:return False
        fee=c*FEE;pnl=c-fee-p["entry_notional"]
        w["cash"]+=max(0.,p["margin"]+pnl);del w["positions"][s]
    w["fees"]+=fee
    w["trades"].append({"day":day,"symbol":s,"side":side,"qty":q,"notional_usdc":c,
        "fee_usdc":fee,"price":c/q,"pnl_ex_funding":pnl,"book":b})
    return True

def liquidatable(p,price,maintenance):
    return p["margin"]+p["qty"]*price-p["entry_notional"]<=p["qty"]*price*maintenance

def liquidate(w,s,day,price,source):
    p=w["positions"].pop(s);w["liquidations"]+=1
    w["trades"].append({"day":day,"symbol":s,"side":"liquidation","qty":p["qty"],
        "price":price,"source":source,"remaining_margin_lost":max(0.,p["margin"])})

def carry(w,s,pair,rows,candles,end,day):
    """Hourly funding rates, trade-price proxy for historical oracle/mark.
    Missing completed hours abort the session; partial hours are unobserved.
    """
    p=w["positions"][s];start=p["checked_ms"]
    if end<start:raise ValueError("nonmonotonic clock")
    if end-start>7*24*HOUR:raise ValueError("gap >7 days; manual review")
    rates={}
    for x in rows:
        raw=int(x["time"]);t=round(raw/HOUR)*HOUR;rate=float(x["fundingRate"])
        if abs(raw-t)>60000:raise ValueError("unexpected funding timestamp")
        if not math.isfinite(rate) or t in rates:raise ValueError("bad funding history")
        rates[t]=rate
    bars={int(x["t"]):x for x in candles}
    first=(start//HOUR+1)*HOUR
    for t in range(first,end+1,HOUR):
        if t not in rates or t not in bars:raise ValueError("missing hourly funding/price "+s+" "+str(t))
        # Prior full hour low (trade price, not actual mark).
        prev=bars.get(t-HOUR)
        if t-HOUR>=start:
            if prev is None:raise ValueError("missing completed hour "+s)
            low=positive(prev["l"])
            if liquidatable(p,low,pair["maintenance"]):
                liquidate(w,s,day,low,"hourly trade-low proxy");return
        px=positive(bars[t]["o"]);payment=p["qty"]*px*rates[t]
        p["margin"]-=payment;w["funding_paid"]+=payment
        if liquidatable(p,px,pair["maintenance"]):
            liquidate(w,s,day,px,"hourly funding/price proxy");return
    if liquidatable(p,pair["mark"],pair["maintenance"]):
        liquidate(w,s,day,pair["mark"],"observed mark");return
    p["checked_ms"]=end

def reference(w,snap,markets,books,lev,day):
    held=set(w["positions"])
    for s in sorted(held):
        p=w["positions"][s]
        if (s=="BTC" and not snap["btc_gate"]) or (s!="BTC" and p["due"]<=day):
            trade(w,s,books[s],markets[s],"sell",0,lev,day)
    equity=value(w,books)
    if snap["btc_gate"]:
        trade(w,"BTC",books["BTC"],markets["BTC"],"buy",w["cash"],lev,day)
    else:
        for s in snap["candidates"]:
            if s in held or s in w["positions"] or sum(k!="BTC" for k in w["positions"])>=10:continue
            trade(w,s,books[s],markets[s],"buy",.1*equity,lev,day,
                  str(date.fromisoformat(day)+timedelta(days=3)))

def main():
    day=paper.now().date();d=str(day)
    st=json.loads(STATE.read_text()) if STATE.exists() else None
    if st and (st["mode"]!="PAPER_ONLY" or st["schema"]!=1):raise ValueError("unexpected state")
    if st and st["last_day"]==d:print("Comparison already recorded",d);return
    rate=fx();conversion=rate["cad_per_usdc_proxy"]
    hp=catalog(info("metaAndAssetCtxs"));np=ndax.markets()
    common=set(hp)&set(np)
    cache=json.loads((CACHE if CACHE.exists() else paper.CANDLES).read_text())
    cache=paper.update_candles(cache,common,day)
    snap=paper.signals(cache,day,common)
    if not st:
        st={"schema":1,"mode":"PAPER_ONLY","initial_cad":1000.,"start_day":d,
            "last_day":None,"wallets":{"ndax_1x":paper.wallet(),
                "hyperliquid_1x":wallet(1000./conversion),"hyperliquid_2x":wallet(1000./conversion)}}
    ws=st["wallets"]
    targets={"BTC"}|set(snap["candidates"])
    nt=targets|set(ws["ndax_1x"]["positions"])
    ht=targets|set(ws["hyperliquid_1x"]["positions"])|set(ws["hyperliquid_2x"]["positions"])
    if not nt<=set(np) or not ht<=set(hp):raise ValueError("held contract unavailable; manual review")
    nb={s:ndax.book(np[s]) for s in sorted(nt)}
    hb={s:book(s,info("l2Book",coin=s)) for s in sorted(ht)}
    end=min(b["observed_ms"] for b in hb.values())
    if abs(int(paper.now().timestamp()*1000)-end)>120000:raise ValueError("stale L2")
    # Same observed market inputs for both perp variants.
    for s in sorted(ht):
        active=[ws[n] for n in NAMES[1:] if s in ws[n]["positions"]]
        if not active:continue
        start=min(w["positions"][s]["checked_ms"] for w in active)
        if end-start>7*24*HOUR:raise ValueError("gap >7 days")
        rows=info("fundingHistory",coin=s,startTime=start,endTime=end)
        bars=info("candleSnapshot",req={"coin":s,"interval":"1h","startTime":start//HOUR*HOUR,"endTime":end})
        for w in active:carry(w,s,hp[s],rows,bars,end,d)
    paper.reference(ws["ndax_1x"],snap,np,nb,d)
    for lev,n in enumerate(NAMES[1:],1):
        w=ws[n];reference(w,snap,hp,hb,lev,d)
        equity=value(w,hb)
        w["history"].append({"day":d,"equity_cad":equity*conversion,"equity_usdc":equity,
             "cash_usdc":w["cash"],"fees_usdc":w["fees"],"funding_paid_usdc":w["funding_paid"],
             "liquidations":w["liquidations"],"fx":rate})
    st.update(last_day=d,snapshot={"day":d,"btc_gate":snap["btc_gate"],
        "candidates":snap["candidates"],"common_market_count":len(common),
        "signal_count":len(snap["universe"]),"ndax_market_count":len(np),
        "hyperliquid_market_count":len(hp),"fx":rate,"observed_at":paper.now().isoformat()})
    atomic_json(CACHE,cache);atomic_json(STATE,st)
    print("VENUE COMPARISON",json.dumps({n:ws[n]["history"][-1] for n in NAMES}),flush=True)

if __name__=="__main__":main()
