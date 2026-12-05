"""Public-data passive-order replay. No credentials, no live order endpoints."""
import argparse
import asyncio
import json
import math
import time
from collections import Counter
from pathlib import Path

from . import ndax_public as ndax
from .market_discovery import fill
from .market_stream import parse as parse_kraken

MAKER=.002
TAKER=.0025
LATENCY=.5
MAX_BOOK_AGE=4.
MAX_REF_AGE=5.
EDGES=(0,10,25,50)
TTLS=(15,60,180)

def trade_rows(raw,instrument):
    # Initial history is not a live execution. Accept public event names only.
    if raw.get("n") not in ("TradeDataUpdateEvent","TradesUpdateEvent","TradeUpdateEvent","OrderTradeEvent"):
        return []
    payload=raw["o"]
    if isinstance(payload,str):payload=json.loads(payload)
    if isinstance(payload,dict):payload=[payload]
    elif isinstance(payload,list) and payload and not isinstance(payload[0],(dict,list)):payload=[payload]
    out=[]
    for r in payload:
        if isinstance(r,dict):
            if "0" in r:r=[r[str(i)] for i in range(9)]
            else:
                keys=("TradeId","ProductPairCode","Quantity","Price","Order1","Order2","TradeTime","Direction","TakerSide")
                r=[r.get(k,r.get("Tradetime") if k=="TradeTime" else None) for k in keys]
        if len(r)<9 or int(r[1])!=instrument:continue
        q,p,stamp=float(r[2]),float(r[3]),float(r[6])/1000
        side=int(r[8])
        if not math.isfinite(q+p+stamp) or min(q,p,stamp)<=0 or side not in (0,1):raise ValueError("invalid trade")
        out.append({"id":str(r[0]),"qty":q,"price":p,"exchange_unix":stamp,"taker":side})
    return out

async def collect(symbol,seconds,path):
    from websockets.asyncio.client import connect
    meta=ndax.markets()[symbol]
    instrument=meta["instrument_id"]
    started=time.monotonic();deadline=started+seconds
    counts=Counter()
    with path.open("w") as out:
        def emit(kind,**data):
            out.write(json.dumps({"kind":kind,"t":time.monotonic()-started,"unix":time.time(),**data},allow_nan=False)+"\n")
            out.flush()
        emit("meta",symbol=symbol,meta=meta)
        async def books():
            while time.monotonic()<deadline:
                t=time.monotonic()
                try:
                    b=await asyncio.to_thread(ndax.book,meta)
                    if time.monotonic()-t<=2:emit("book",book=b,request_started=t-started)
                    else:emit("book_error",error="slow snapshot")
                except Exception as exc:emit("book_error",error=str(exc))
                await asyncio.sleep(max(0,3-(time.monotonic()-t)))
        async def feed(v):
            url="wss://ws.kraken.com/v2" if v=="kraken" else "wss://api.ndax.io/WSGateway/"
            sub={"method":"subscribe","params":{"channel":"ticker","symbol":[symbol+"/CAD"],"event_trigger":"bbo","snapshot":True}} if v=="kraken" else {"m":0,"i":2,"n":"SubscribeTrades","o":json.dumps({"OMSId":1,"InstrumentId":instrument,"IncludeLastCount":1})}
            seen=set()
            try:
                async with connect(url,open_timeout=15,ping_interval=10,ping_timeout=10) as ws:
                    await ws.send(json.dumps(sub))
                    while time.monotonic()<deadline:
                        try:msg=json.loads(await asyncio.wait_for(ws.recv(),timeout=max(.01,deadline-time.monotonic())))
                        except asyncio.TimeoutError:break
                        if v=="kraken":
                            for q in parse_kraken(v,msg,symbol,instrument):emit("ref",bid=q["bid"],ask=q["ask"])
                        else:
                            name=str(msg.get("n"));counts[name]+=1
                            if counts[name]<=2:emit("diagnostic",name=name,raw=msg)
                            for tr in trade_rows(msg,instrument):
                                if tr["id"] not in seen:
                                    seen.add(tr["id"]);emit("trade",**tr)
            except Exception as exc:emit("feed_error",venue=v,error=str(exc))
            finally:emit("feed_end",venue=v)
        await asyncio.gather(books(),feed("kraken"),feed("ndax"))
        emit("end",messages=dict(counts))
    return meta

def consume(order,tr):
    # Same-price volume first consumes all original visible queue.
    # No queue credit for cancellations. Strict-through also needs enough
    # qualifying trade volume; do not assume a full fill from a tiny print.
    if tr["taker"]!=(1 if order["side"]=="buy" else 0):return 0.
    p=tr["price"];limit=order["price"]
    if (order["side"]=="buy" and p>limit) or (order["side"]=="sell" and p<limit):return 0.
    q=tr["qty"]
    # Keep original queue even on through prints: deliberately pessimistic.
    ahead=min(order["ahead"],q);order["ahead"]-=ahead
    return min(order["remaining"],q-ahead)

def replay(events,meta,edge,ttl,capital=50.,reference=True):
    cash=capital;qty=0.;order=None;book=ref=None
    fills=[];submitted=expired=completed_buys=completed_sells=0;max_inventory=0.;last_book=None
    start=events[0]["t"] if events else 0.
    end=events[-1]["t"] if events else start
    for e in events:
        t=e["t"];kind=e["kind"]
        if kind=="book":book=e;last_book=e
        elif kind=="ref":ref=e
        elif kind=="book_error":book=None
        elif kind in ("feed_error","feed_end"):
            order=None;break
        # Expiry includes assumed cancellation latency: no immediate replacement.
        if order and t>=order["expires"]:
            expired+=1;order=None
        fresh=book and t-book["t"]<=MAX_BOOK_AGE and ref and t-ref["t"]<=MAX_REF_AGE
        if order and kind=="book" and not order["confirmed"] and t>=order["active"]:
            b=book["book"];p=order["price"]
            levels=b["bids"] if order["side"]=="buy" else b["asks"]
            crossing=p>=b["asks"][0][0] if order["side"]=="buy" else p<=b["bids"][0][0]
            at=next((q for price,q in levels if price==p),None)
            if crossing or at is None:order=None
            else:
                order["confirmed"]=True
                order["ahead"]=max(order["ahead"],at)
                order["active_unix"]=e["unix"]
        if order and order["confirmed"] and kind=="trade" and t>=order["active"] and t<order["expires"]:
            # Exchange clock must also place execution after the simulated order.
            if e["exchange_unix"]>=order["active_unix"] and e["unix"]-e["exchange_unix"]<=5:
                amount=consume(order,e)
                if amount>0:
                    p=order["price"];cost=amount*p
                    if order["side"]=="buy":
                        cash-=cost*(1+MAKER);qty+=amount
                    else:
                        cash+=cost*(1-MAKER);qty-=amount
                    order["remaining"]-=amount
                    fills.append({"t":t,"side":order["side"],"qty":amount,"price":p,"trade_id":e["id"]})
                    max_inventory=max(max_inventory,qty*p)
                    if order["remaining"]<=1e-12:
                        completed_buys+=int(order["side"]=="buy")
                        completed_sells+=int(order["side"]=="sell")
                        order=None
        # Only submit on an actual book snapshot, not on every ref tick.
        if kind!="book" or not fresh or order or t+LATENCY>=end:continue
        b=book["book"];bid,bq=b["bids"][0];ask,aq=b["asks"][0]
        fair=(ref["bid"]+ref["ask"])/2
        sell_qty=ndax.floor_step(max(0,qty),meta["step"])
        if sell_qty>=meta["min_qty"] and sell_qty*ask>=meta["min_cost"]:
            side,p,q,ahead="sell",ask,sell_qty,aq
            if reference and p<fair*(1+edge/10000):continue
        else:
            side,p,ahead="buy",bid,bq
            if reference and p>fair*(1-edge/10000):continue
            q=ndax.floor_step(min(cash,capital/2)/(p*(1+MAKER)),meta["step"])
            if q<meta["min_qty"] or q*p<meta["min_cost"]:continue
        # Existing price levels avoid inventing unknown price increments.
        order={"side":side,"price":p,"remaining":q,"ahead":ahead,
               "confirmed":False,"active":t+LATENCY,"active_unix":e["unix"]+LATENCY,
               "expires":t+ttl+LATENCY}
        submitted+=1
    # End inventory valued against displayed bids after taker fee. Not a fill.
    liquidation=0. if qty<=1e-12 else None
    if qty>1e-12 and last_book and end-last_book["t"]<=MAX_BOOK_AGE:
        gross=fill(last_book["book"]["bids"],qty)
        if gross is not None:liquidation=gross*(1-TAKER)
    equity=None if liquidation is None else cash+liquidation
    return {"edge_bps":edge,"ttl_s":ttl,"reference":reference,"submitted":submitted,
            "expired":expired,"buy_fills":sum(f["side"]=="buy" for f in fills),
            "sell_fills":sum(f["side"]=="sell" for f in fills),
            "completed_buys":completed_buys,"completed_sells":completed_sells,"fill_events":len(fills),"cash":cash,"inventory":qty,"max_inventory_cad":max_inventory,
            "liquidation_value_cad":liquidation,"pnl_cad":None if equity is None else equity-capital,
            "fills":fills}

def evaluate(events,capital=50):
    meta=next(e["meta"] for e in events if e["kind"]=="meta")
    rows=[e for e in events if e["kind"]!="meta"]
    ends=[e["t"] for e in rows if e["kind"] in ("feed_end","feed_error")]
    cutoff=min(ends,default=rows[-1]["t"])
    rows=[e for e in rows if e["t"]<cutoff]
    split=cutoff*.6
    train=[e for e in rows if e["t"]<split];test=[e for e in rows if e["t"]>=split]
    candidates=[replay(train,meta,e,t,capital) for e in EDGES for t in TTLS]
    eligible=[r for r in candidates if r["completed_buys"]>=3 and r["completed_sells"]>=3 and r["pnl_cad"] is not None]
    best=max(eligible,key=lambda r:r["pnl_cad"]) if eligible else None
    held=replay(test,meta,best["edge_bps"],best["ttl_s"],capital) if best else None
    controls=[replay(test,meta,0,t,capital,False) for t in TTLS]
    return {"counts":dict(Counter(e["kind"] for e in rows)),"duration_s":cutoff,
            "train_candidates":candidates,"selected":best,"holdout":held,"holdout_controls":controls,
            "diagnostics":[e for e in events if e["kind"] in ("diagnostic","feed_error","end")],
            "limitations":"Paper only: periodic L2 snapshots, no verified full queue sequence, assumes 500ms minimum order/cancel lag and requires a subsequent non-crossing snapshot at the order price; same-price/through prints consume original queue, cancellations never count. Hidden liquidity, intervening orders, and clock uncertainty remain. Ending liquidation is a valuation, not an executed order. Minimum CAD 5 assumed by existing adapter."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--symbol",default="BTC");p.add_argument("--seconds",type=int,default=900)
    p.add_argument("--raw",default="passive-events.jsonl");p.add_argument("--output",default="passive-report.json")
    p.add_argument("--replay",action="store_true")
    a=p.parse_args();raw=Path(a.raw)
    if not a.replay:asyncio.run(collect(a.symbol,a.seconds,raw))
    events=[json.loads(line) for line in raw.read_text().splitlines()]
    r=evaluate(events);r["symbol"]=a.symbol
    Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k not in ("train_candidates","diagnostics")},allow_nan=False))
    print(json.dumps({"diagnostics":r["diagnostics"]},allow_nan=False))
    if r["counts"].get("trade",0)<10 or r["counts"].get("book",0)<20 or r["counts"].get("ref",0)<20:raise SystemExit("insufficient live data; see report")
if __name__=="__main__":main()
