"""Extended public orderbook/trade pilot. No orders, credentials or funding."""
import argparse,asyncio,json,math,time,statistics,urllib.request
from pathlib import Path
from collections import Counter
from decimal import Decimal,ROUND_DOWN
HOST="api.starknet.extended.exchange"
FEES={"extended":(0.,3.5),"hyperliquid_reference":(1.5,4.5),"ndax_reference":(20.,20.),"hypothetical_rebate":(-.1,3.5)}
# USD-equivalent collateral proxy, not 50 US dollars of funding.
CAPITAL=35.0

def catalog():
    with urllib.request.urlopen(urllib.request.Request("https://"+HOST+"/api/v1/info/markets",headers={"User-Agent":"KryKry-paper-research"}),timeout=25) as r:
        raw=json.load(r)
    if raw["status"]!="OK":raise ValueError("market catalog failed")
    out=[]
    for m in raw["data"]:
        if m.get("active") is not True or m.get("isRfq") is not False or m.get("isOffHours") is True or m.get("type")!="PERPETUAL" or m.get("tradingHours")!="CONTINUOUS":continue
        try:
            c=m["tradingConfig"];s=m["marketStats"];b=float(s["bidPrice"]);a=float(s["askPrice"]);vol=float(s["dailyVolume"])
            mn=float(c["minOrderSize"]);step=float(c["minOrderSizeChange"])
            if not all(math.isfinite(x) and x>0 for x in (b,a,vol,mn,step)) or a<=b:continue
            out.append(dict(name=m["name"],asset=m["assetName"],volume=vol,spread_bps=20000*(a-b)/(a+b),
                min_notional=mn*a,min_qty=mn,step=step,max_lev=float(c["maxLeverage"]),funding_rate=s.get("fundingRate"),next_funding=s.get("nextFundingRate")))
        except (KeyError,ValueError,TypeError):continue
    return sorted(out,key=lambda r:r["volume"])

def select(rows):
    eligible=[r for r in rows if r["min_notional"]<=CAPITAL*.8 and 0<r["spread_bps"]<=100 and r["volume"]>=10000]
    btc=next((r for r in eligible if r["asset"]=="BTC"),None)
    niches=[r for r in eligible if r["asset"] not in ("BTC","ETH","SOL")]
    # Prespecified low/middle/high liquidity quantiles, not hindsight winners.
    chosen=[niches[int((len(niches)-1)*q)] for q in (.1,.4,.7)] if niches else []
    return list({r["name"]:r for r in ([btc] if btc else [])+chosen}.values())

def decode(kind,msg,name):
    if kind=="book":
        if msg["type"]!="SNAPSHOT":raise ValueError("expected BBO snapshot")
        d=msg["data"]
        if d["m"]!=name:raise ValueError("wrong market")
        b,a=d["b"][0],d["a"][0]
        p,q,r,s=map(float,(b["p"],b.get("c",b.get("q")),a["p"],a.get("c",a.get("q"))))
        if not all(math.isfinite(x) and x>0 for x in (p,q,r,s)) or p>=r:raise ValueError("invalid BBO")
        return [dict(kind="book",bid=p,bq=q,ask=r,aq=s,exchange_ms=int(msg["ts"]))]
    out=[]
    for d in msg["data"]:
        if d["m"]!=name:raise ValueError("wrong trade market")
        if d["tT"]!="TRADE":continue
        p,q=float(d["p"]),float(d["q"])
        if d["S"] not in ("BUY","SELL") or min(p,q)<=0 or not math.isfinite(p+q):raise ValueError("invalid trade")
        out.append(dict(kind="trade",price=p,qty=q,side=d["S"],id=str(d["i"]),exchange_ms=int(d["T"])))
    return out

def age_status(kind,exchange_ms,recv_ms,started,elapsed):
    lag=recv_ms-exchange_ms
    if -1000<=lag<=5000:return "fresh"
    if kind=="trade" and not started and elapsed<=30 and lag>5000:return "startup_history"
    return "invalid"

async def collect(m,seconds):
    from websockets.asyncio.client import connect
    name=m["name"];start=time.monotonic();end=start+seconds;events=[];errors=[];seen=set();counts=Counter();diagnostics=[]
    async def stream(kind,path):
        seq=None;started=False
        try:
            async with connect("wss://"+HOST+"/stream.extended.exchange/v1/"+path,open_timeout=15,additional_headers={"User-Agent":"KryKry-paper-research"},max_size=2**22) as ws:
                while time.monotonic()<end:
                    try:raw=await asyncio.wait_for(ws.recv(),max(.01,end-time.monotonic()))
                    except asyncio.TimeoutError:break
                    msg=json.loads(raw);now=time.monotonic()-start;unix=int(time.time()*1000)
                    n=int(msg["seq"])
                    if seq is not None and n!=seq+1:raise ValueError("sequence gap")
                    seq=n
                    if counts[kind+"_messages"]<2:
                        diagnostics.append(dict(kind=kind,recv_ms=unix,message=msg))
                    counts[kind+"_messages"]+=1
                    for e in decode(kind,msg,name):
                        status=age_status(kind,e["exchange_ms"],unix,started,now)
                        if status=="startup_history":
                            counts["startup_history_skipped"]+=1;continue
                        if status!="fresh":raise ValueError("stale or skewed exchange time: lag_ms="+str(unix-e["exchange_ms"]))
                        started=True
                        if kind=="trade":
                            if e["id"] in seen:raise ValueError("duplicate trade")
                            seen.add(e["id"])
                        e.update(t=now,recv_ms=unix);events.append(e);counts[kind]+=1
        except Exception as e:errors.append(kind+": "+str(e))
    await asyncio.gather(stream("book","orderbooks/"+name+"?depth=1"),stream("trade","publicTrades/"+name))
    return dict(market=m,events=events,errors=errors,diagnostics=diagnostics,counts=dict(counts),duration_s=time.monotonic()-start)

def floor_step(q,step):
    return float((Decimal(str(q))/Decimal(str(step))).to_integral_value(rounding=ROUND_DOWN)*Decimal(str(step)))

def consume(o,e):
    # Only same-price prints count; never credit cancellations or through prints.
    if e["side"]!=("SELL" if o["side"]=="buy" else "BUY") or e["price"]!=o["price"]:return 0.
    q=e["qty"];ahead=min(q,o["ahead"]);o["ahead"]-=ahead
    return min(o["left"],q-ahead)

def replay(events,m,maker,taker,ttl,minspread,latency=.5,capital=CAPITAL):
    # 1x long-only collateral proxy. Identical tape for all fee scenarios.
    cash=capital;qty=0.;o=None;book=None;submitted=expired=cancelled=0;fills=Counter();fees=0.;funding=0.;turnover=0.;last_submit=-100.;last_end=events[-1]["t"] if events else 0
    next_funding=float(m.get("next_funding") or 0)
    if next_funding and next_funding<10**12:next_funding*=1000
    # Stress 5 bps per hour boundary on gross exposure. Ignore favorable funding.
    last_hour=None;cycle_start=None;cycles=0
    for e in events:
        t=e["t"]
        hour=e["recv_ms"]//3600000
        if last_hour is not None and hour>last_hour and qty>0 and book:
            f=qty*book["bid"]*.0005*(hour-last_hour);cash-=f;funding+=f
        last_hour=hour
        if e["kind"]=="book":book=e
        if o and t>=o["expiry"]:expired+=1;o=None
        if o and e["kind"]=="book":
            p=e["bid"] if o["side"]=="buy" else e["ask"];q=e["bq"] if o["side"]=="buy" else e["aq"]
            # Cancel on any departure from the visible BBO, even if through.
            if p!=o["price"]:
                cancelled+=1;o=None
            elif not o["confirmed"] and t>=o["active"]:
                o["ahead"]=max(o["ahead"],q);o["confirmed"]=True;o["confirmed_ms"]=e["recv_ms"]
        if o and o["confirmed"] and e["kind"]=="trade" and book and t-book["t"]<=2 and e["exchange_ms"]>=o["confirmed_ms"]:
            amt=consume(o,e)
            if amt>0:
                v=amt*o["price"];fee=v*maker/10000;fees+=fee;turnover+=v
                if o["side"]=="buy":
                    if qty<=1e-12:cycle_start=t
                    cash-=v+fee;qty+=amt
                else:
                    cash+=v-fee;qty-=amt
                    if qty<=1e-12:qty=0.;cycles+=1
                fills[o["side"]]+=1;o["left"]-=amt
                if o["left"]<=1e-12:o=None
        if e["kind"]!="book" or o or t-last_submit<1 or t+latency>=last_end:continue
        b,a=e["bid"],e["ask"];spread=20000*(a-b)/(a+b)
        if qty>=m["min_qty"]:
            side,p,q,ahead="sell",a,floor_step(qty,m["step"]),e["aq"]
        else:
            if spread<minspread:continue
            side,p,ahead="buy",b,e["bq"]
            q=floor_step(max(0,min(cash,capital*.8))/(p*(1+max(0,maker)/10000)),m["step"])
        if q<m["min_qty"]:continue
        o=dict(side=side,price=p,left=q,ahead=ahead,active=t+latency,expiry=t+latency+ttl,confirmed=False)
        submitted+=1;last_submit=t
    # Conservative terminal exit: only visible top-of-book depth, otherwise unresolved.
    equity=cash;exitfee=0.
    if qty>1e-12:
        if book is None or last_end-book["t"]>2 or qty>book["bq"]:equity=None
        else:
            exitfee=qty*book["bid"]*taker/10000;equity=cash+qty*book["bid"]-exitfee
    return dict(submitted=submitted,expired=expired,cancelled=cancelled,buy_fills=fills["buy"],sell_fills=fills["sell"],roundtrips=cycles,
       inventory=qty,turnover=turnover,fees=fees+exitfee,funding_stress=funding,net=None if equity is None else equity-capital)

def evaluate(tape):
    e=tape["events"];m=tape["market"]
    b=[r for r in e if r["kind"]=="book"];t=[r for r in e if r["kind"]=="trade"]
    valid=not tape["errors"] and len(b)>=100 and len(t)>=20 and b[-1]["t"]-b[0]["t"]>=.85*tape["duration_s"]
    report=dict(market=m,counts=tape["counts"],errors=tape["errors"],diagnostics=tape.get("diagnostics",[]),duration_s=tape["duration_s"],valid=valid,
       median_spread_bps=statistics.median([20000*(x["ask"]-x["bid"])/(x["ask"]+x["bid"]) for x in b]) if b else None)
    if not valid:return report
    split=e[0]["t"]+.6*(e[-1]["t"]-e[0]["t"]);train=[x for x in e if x["t"]<split];test=[x for x in e if x["t"]>=split]
    grid=[(ttl,sp,lat) for ttl in (5,15,60) for sp in (0,2,5,10) for lat in (.25,1.)]
    candidates=[dict(ttl=ttl,spread=sp,latency=lat,**replay(train,m,*FEES["extended"],ttl,sp,lat)) for ttl,sp,lat in grid]
    eligible=[r for r in candidates if r["roundtrips"]>=3 and r["net"] is not None]
    best=max(eligible,key=lambda x:x["net"]) if eligible else None
    report.update(train=candidates,selected=best,holdout=None if not best else {name:replay(test,m,*fee,best["ttl"],best["spread"],best["latency"]) for name,fee in FEES.items()})
    return report

async def main_async(seconds):
    rows=await asyncio.to_thread(catalog);chosen=select(rows)
    print("selected",json.dumps(chosen),flush=True)
    tapes=await asyncio.gather(*(collect(m,seconds) for m in chosen))
    Path("site").mkdir(exist_ok=True)
    def write(n,d):Path("site",n).write_text(json.dumps(d,separators=(",",":"),allow_nan=False))
    write("lowfee-maker-v1.json",dict(capital_usd_proxy=CAPITAL,catalog=rows,selected=chosen,fees_bps=FEES,results=[evaluate(t) for t in tapes],
       warning="Paper-only top-of-book queue proxy, same-price prints only, no cancellations credited, no actual orders. No proof of fills, fee portability or regulatory eligibility. Funding stress not actual. 1x only, no liquidation engine. Short pilot; no statistically established edge."))
    # Store separate tape per market to avoid GitHub object limit.
    for i,t in enumerate(tapes):write("lowfee-maker-v1-tape-"+str(i)+".json",t)
    print("report",json.dumps([dict(market=t["market"]["name"],counts=t["counts"],errors=t["errors"]) for t in tapes]),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--seconds",type=int,default=600);a=p.parse_args()
    if not 60<=a.seconds<=900:p.error("60–900 seconds")
    asyncio.run(main_async(a.seconds))
if __name__=="__main__":main()
