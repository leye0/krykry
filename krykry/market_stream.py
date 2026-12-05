"""Public BBO streaming pilot. No trading; NDAX L1 has no displayed sizes."""
import argparse
import asyncio
import json
import math
import time
from pathlib import Path
import numpy as np
from . import ndax_public
from .market_discovery import FEES

VENUES=("kraken","ndax")
GRID=.25
LAGS=(0,1,2,4,8,12,20)
HORIZONS=(1,4,12,20)
THRESHOLDS=(2,5,10,25)

def ndax_request(instrument):
    return {"m":0,"i":2,"n":"SubscribeLevel1","o":json.dumps({"OMSId":1,"InstrumentId":instrument})}

def parse(venue, raw, symbol, instrument):
    if venue=="kraken":
        if raw.get("success") is False:raise ValueError(str(raw))
        if raw.get("channel")!="ticker":return []
        source=[(x["bid"],x["ask"],x.get("timestamp"),x.get("bid_qty"),x.get("ask_qty"))
                for x in raw["data"] if x["symbol"]==symbol+"/CAD"]
    else:
        if raw.get("n") not in ("SubscribeLevel1","Level1UpdateEvent","Leve1UpdateEvent"):return []
        x=raw["o"]
        if isinstance(x,str):x=json.loads(x)
        if int(x["InstrumentId"])!=instrument:return []
        source=[(x["BestBid"],x["BestOffer"],x.get("TimeStamp"),None,None)]
    out=[]
    for bid,ask,stamp,bq,aq in source:
        bid,ask=float(bid),float(ask)
        if not math.isfinite(bid+ask) or not 0<bid<ask:continue
        out.append({"bid":bid,"ask":ask,"source_time":stamp,"bid_qty":bq,"ask_qty":aq})
    return out

async def capture(symbol,seconds,path):
    from websockets.asyncio.client import connect
    instrument=ndax_public.markets()[symbol]["instrument_id"]
    start=time.monotonic()
    deadline=start+seconds
    counts={v:0 for v in VENUES}
    with path.open("w") as out:
        def emit(row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
            out.flush()
        async def feed(v):
            url="wss://ws.kraken.com/v2" if v=="kraken" else "wss://api.ndax.io/WSGateway/"
            sub={"method":"subscribe","params":{"channel":"ticker","symbol":[symbol+"/CAD"],"event_trigger":"bbo","snapshot":True}} if v=="kraken" else ndax_request(instrument)
            try:
                async with connect(url,open_timeout=15,ping_interval=10,ping_timeout=10) as ws:
                    await ws.send(json.dumps(sub))
                    while time.monotonic()<deadline:
                        try: raw=await asyncio.wait_for(ws.recv(),timeout=max(.01,deadline-time.monotonic()))
                        except asyncio.TimeoutError:break
                        t=time.monotonic()-start
                        msg=json.loads(raw)
                        for q in parse(v,msg,symbol,instrument):
                            emit({"venue":v,"t":t,"received_unix":time.time(),**q})
                            counts[v]+=1
            except Exception as exc:
                emit({"venue":v,"t":time.monotonic()-start,"error":str(exc)})
                return
            finally:
                emit({"venue":v,"t":time.monotonic()-start,"end":True})
        await asyncio.gather(*(feed(v) for v in VENUES))
    return counts

def grid(events,step=GRID,max_age=10):
    # As-of joins by common local monotonic receive clock; no interpolation.
    end=min((min((x["t"] for x in events if x["venue"]==v and ("end" in x or "error" in x)),default=0) for v in VENUES),default=0)
    if end<=0:return np.empty((0,2,2))
    series=np.full((int(end/step),2,2),np.nan)
    for j,v in enumerate(VENUES):
        rows=[x for x in events if x["venue"]==v and "bid" in x]
        p=0;last=None
        for i in range(len(series)):
            t=(i+1)*step
            while p<len(rows) and rows[p]["t"]<=t:
                last=rows[p];p+=1
            if last is not None and t-last["t"]<=max_age:
                series[i,j]=[last["bid"],last["ask"]]
    return series

def corr(a,leader,lag):
    r=np.diff(np.log(a.mean(axis=2)),axis=0)
    x=r[:,leader];y=r[:,1-leader]
    if lag:x,y=x[:-lag],y[lag:]
    ok=np.isfinite(x)&np.isfinite(y)
    x,y=x[ok],y[ok]
    val=float(np.corrcoef(x,y)[0,1]) if len(x)>=30 and np.std(x)>0 and np.std(y)>0 else None
    return {"lag_ms":int(lag*GRID*1000),"n":len(x),"r":val if val is not None and math.isfinite(val) else None}

def study(a,leader,threshold,horizon,delay=1):
    # Quote-only taker markouts: no claim of executable fills or realized P&L.
    # NDAX L1 lacks sizes; no trade simulation until verified L2 is available.
    follower=1-leader
    fee=FEES[VENUES[follower]][1]+.0005
    mids=a.mean(axis=2)
    vals=[];i=1
    while i+delay+horizon<len(a):
        if not np.isfinite(mids[i-1:i+1]).all():i+=1;continue
        d=10000*np.log(mids[i]/mids[i-1])
        if d[leader]<threshold or d[leader]-d[follower]<threshold:i+=1;continue
        j=i+delay;k=j+horizon
        if np.isfinite(a[i:k+1]).all():
            vals.append(10000*(a[k,follower,0]*(1-fee)/(a[j,follower,1]*(1+fee))-1))
            i=k+1
        else:i+=1
    return {"threshold_bps":threshold,"delay_ms":int(delay*GRID*1000),"hold_ms":int(horizon*GRID*1000),
            "n":len(vals),"mean_net_quote_bps":float(np.mean(vals)) if vals else None,
            "positive_fraction":float(np.mean(np.array(vals)>0)) if vals else None}

def evaluate(events):
    a=grid(events);split=int(len(a)*.6)
    train,test=a[:split],a[split:]
    results=[]
    for j,v in enumerate(VENUES):
        candidates=[study(train,j,t,h,d) for t in THRESHOLDS for h in HORIZONS for d in (1,2,4)]
        eligible=[c for c in candidates if c["n"]>=10]
        best=max(eligible,key=lambda x:x["mean_net_quote_bps"]) if eligible else None
        held=study(test,j,best["threshold_bps"],best["hold_ms"]//250,best["delay_ms"]//250) if best else None
        results.append({"leader":v,"follower":VENUES[1-j],"train_corr":[corr(train,j,l) for l in LAGS],
                        "holdout_corr":[corr(test,j,l) for l in LAGS],"train_best":best,"holdout":held,
                        "all_train_markouts":candidates})
    return {"grid_ms":250,"grid_rows":len(a),"paired_valid_rows":int(np.isfinite(a).all(axis=(1,2)).sum()),
            "events":{v:sum(x["venue"]==v and "bid" in x for x in events) for v in VENUES},
            "errors":[x for x in events if "error" in x],"directions":results,
            "limitations":"Local arrival time includes network and venue batching; 10s stale cutoff, not exchange-clock causality. Quote-only markouts include fees + 5bps per side but no depth or fills. No maker assumptions. Pilot, not evidence of profit."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--symbol",default="BTC");p.add_argument("--seconds",type=int,default=600)
    p.add_argument("--raw",default="ws-events.jsonl");p.add_argument("--output",default="ws-report.json")
    p.add_argument("--replay",action="store_true")
    a=p.parse_args();raw=Path(a.raw)
    if not a.replay:asyncio.run(capture(a.symbol,a.seconds,raw))
    events=[json.loads(line) for line in raw.read_text().splitlines()]
    r=evaluate(events);r["symbol"]=a.symbol
    Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps({**r,"directions":[{k:v for k,v in d.items() if k!="all_train_markouts"} for d in r["directions"]]},allow_nan=False))
    if min(r["events"].values())<10 or r["paired_valid_rows"]<100:raise SystemExit("insufficient paired streaming data")
if __name__=="__main__":main()
