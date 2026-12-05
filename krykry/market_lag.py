"""Paired public CAD order books: lead/lag, chronological paper simulation."""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

import numpy as np
from . import ndax_public as ndax
from .market_discovery import kraken, kbook, fill, quantity_for_cash, FEES

VENUES=("kraken","ndax")
THRESHOLDS=(10,25,50)
HORIZONS=(1,2,3,6,12)

def timed(fn):
    start=time.time()
    book=fn()
    end=time.time()
    return {"start":start,"end":end,"book":book}

def valid_pair(a,b,scheduled,interval):
    # Conservative: compare request intervals, not exchange event timestamps.
    return (max(a["end"]-a["start"],b["end"]-b["start"])<=2
            and abs(a["end"]-b["end"])<=1.5
            and min(a["start"],b["start"])>=scheduled-.1
            and max(a["end"],b["end"])<scheduled+interval)

def collect(symbol, seconds, interval, output):
    meta=kraken("AssetPairs",country_code="CA")
    label=("XBT" if symbol=="BTC" else symbol)+"/CAD"
    matches=[(k,v) for k,v in meta.items() if v.get("wsname")==label and v.get("status")=="online"]
    if len(matches)!=1: raise ValueError("Kraken CAD market missing or ambiguous")
    key,kmeta=matches[0]
    nmeta=ndax.markets()[symbol]
    def nb():
        return {**ndax.book(nmeta),**{k:nmeta[k] for k in ("step","min_qty","min_cost")},"venue":"ndax"}
    rows=[]
    started=time.time()
    with ThreadPoolExecutor(max_workers=2) as pool, output.open("w") as out:
        for i in range(int(seconds/interval)):
            target=started+i*interval
            time.sleep(max(0,target-time.time()))
            row={"i":i,"scheduled":target,"symbol":symbol,"valid":False}
            if time.time()-target>1:
                row["error"]="sampling deadline missed"
            else:
                futures={v:pool.submit(timed,fn) for v,fn in (("kraken",lambda:kbook(key,kmeta)),("ndax",nb))}
                try:
                    quotes={v:f.result() for v,f in futures.items()}
                    row["quotes"]=quotes
                    row["valid"]=valid_pair(quotes["kraken"],quotes["ndax"],target,interval)
                    if not row["valid"]:row["error"]="latency/skew rejected"
                except Exception as exc:
                    row["error"]=str(exc)
                finally:
                    # Never overlap requests with the next scheduled sample.
                    for f in futures.values():
                        try:f.result()
                        except Exception:pass
            rows.append(row)
            out.write(json.dumps(row,allow_nan=False)+"\n")
            out.flush()
    return rows

def book(row,venue):
    return row["quotes"][venue]["book"]

def mid(row,venue):
    b=book(row,venue)
    return (b["bids"][0][0]+b["asks"][0][0])/2

def change(a,b,venue):
    return 10000*math.log(mid(b,venue)/mid(a,venue))

def correlation(rows,leader,follower,lag):
    # lag zero is contemporaneous; positive lag is a future follower return.
    x,y=[],[]
    for i in range(1,len(rows)-lag):
        segment=rows[i-1:i+lag+1]
        if not all(r["valid"] for r in segment):continue
        if segment[-1]["i"]-segment[0]["i"]!=len(segment)-1:continue
        x.append(change(rows[i-1],rows[i],leader))
        y.append(change(rows[i+lag-1],rows[i+lag],follower))
    r=None
    if len(x)>=10 and np.std(x)>0 and np.std(y)>0:
        r=float(np.corrcoef(x,y)[0,1])
        if not math.isfinite(r):r=None
    return {"lag_samples":lag,"n":len(x),"correlation":r}

def buy(b,cash,fee):
    q=quantity_for_cash(b["asks"],cash/(1+fee))
    if q is None:return None
    step=Decimal(str(b["step"]))
    q=float((Decimal(str(q))/step).to_integral_value(rounding=ROUND_DOWN)*step)
    if q<=0 or q<b["min_qty"]:return None
    cost=fill(b["asks"],q)
    if cost is None or cost<b["min_cost"] or cost*(1+fee)>cash+1e-8:return None
    return q,cost*(1+fee)

def sell(b,q,fee):
    gross=fill(b["bids"],q)
    if gross is None or gross<b["min_cost"]:return None
    return gross*(1-fee)

def simulate(rows,leader,follower,threshold,horizon,capital=50.,extra_bps=5.):
    # Signal at i, entry no earlier than i+1. Exit at/after entry+horizon.
    # Fixed max ticket, no borrowing, no short, non-overlapping positions.
    fee=FEES[follower][1]+extra_bps/10000
    equity=capital
    trades=[]
    signals=missed=delayed=0
    unresolved=None
    i=1
    while i+1<len(rows):
        a,b=rows[i-1],rows[i]
        if not (a["valid"] and b["valid"]) or b["i"]!=a["i"]+1:
            i+=1;continue
        lead,follow=change(a,b,leader),change(a,b,follower)
        if lead<threshold or lead-follow<threshold:
            i+=1;continue
        signals+=1
        j=i+1
        if not rows[j]["valid"] or rows[j]["i"]!=b["i"]+1:
            missed+=1;i+=1;continue
        # Leave room for intended exit within the predeclared segment.
        if j+horizon>=len(rows):break
        opened=buy(book(rows[j],follower),min(capital,equity),fee) if equity>0 else None
        if opened is None:
            missed+=1;i+=1;continue
        q,cost=opened
        k=j+horizon
        proceeds=None
        while k<len(rows):
            if rows[k]["valid"]:
                proceeds=sell(book(rows[k],follower),q,fee)
                if proceeds is not None:break
            k+=1
        if k==len(rows):
            unresolved={"entry":rows[j]["i"],"quantity":q,"cost":cost}
            break
        delayed+=int(k>j+horizon)
        pnl=proceeds-cost
        equity+=pnl
        trades.append({"signal":b["i"],"entry":rows[j]["i"],"exit":rows[k]["i"],"pnl_cad":pnl,"cost_cad":cost})
        i=k+1
    return {"threshold_bps":threshold,"horizon_samples":horizon,"signals":signals,
            "missed_entries":missed,"delayed_exits":delayed,"unresolved":unresolved,
            "trades":len(trades),"pnl_cad":equity-capital,"wins":sum(t["pnl_cad"]>0 for t in trades),
            "capital_return_pct":100*(equity/capital-1),"trades_detail":trades}

def evaluate(rows,interval=5,capital=50.):
    if len(rows)<20:raise ValueError("too few scheduled samples")
    split=int(len(rows)*.6)
    train,test=rows[:split],rows[split:]
    results=[]
    for leader,follower in (VENUES,VENUES[::-1]):
        candidates=[simulate(train,leader,follower,t,h,capital) for t in THRESHOLDS for h in HORIZONS]
        qualified=[r for r in candidates if r["trades"]>=5 and r["unresolved"] is None]
        selected=max(qualified,key=lambda r:(r["pnl_cad"],r["trades"])) if qualified else None
        held=simulate(test,leader,follower,selected["threshold_bps"],selected["horizon_samples"],capital) if selected else None
        results.append({"leader":leader,"follower":follower,"train_candidates":candidates,
                        "selected_train":selected,"holdout":held,
                        "train_correlations":[correlation(train,leader,follower,h) for h in (0,*HORIZONS)],
                        "holdout_correlations":[correlation(test,leader,follower,h) for h in (0,*HORIZONS)],
                        "positive_pilot":bool(held and selected["pnl_cad"]>0 and held["trades"]>=10 and held["unresolved"] is None and held["pnl_cad"]>0)})
    return {"symbol":rows[0]["symbol"],"interval_seconds":interval,"capital_cad":capital,
            "scheduled_samples":len(rows),"valid_samples":sum(r["valid"] for r in rows),
            "train_samples":len(train),"holdout_samples":len(test),"directions":results,
            "errors":[{"i":r["i"],"error":r.get("error")} for r in rows if not r["valid"]],
            "limitations":"REST observation times, not exchange event timestamps; 5s+ simulated reaction; depth/fees + 5bps each side; no actual fills. Pilot only, no statistical significance or selection-adjusted proof. Unresolved positions invalidate candidate."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--symbol",default="BTC")
    p.add_argument("--seconds",type=int,default=300)
    p.add_argument("--interval",type=int,default=5)
    p.add_argument("--capital",type=float,default=50)
    p.add_argument("--output",default="lag-report.json")
    p.add_argument("--raw",default="lag-samples.jsonl")
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    if a.interval<5 or a.seconds<a.interval*20 or not math.isfinite(a.capital) or a.capital<=0:p.error("invalid duration, interval or capital")
    raw=Path(a.raw)
    rows=[json.loads(x) for x in raw.read_text().splitlines()] if a.replay else collect(a.symbol,a.seconds,a.interval,raw)
    report=evaluate(rows,a.interval,a.capital)
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("directions","errors")}))
    for d in report["directions"]:
        print(json.dumps({k:v for k,v in d.items() if k!="train_candidates"},allow_nan=False))
    if report["valid_samples"]<20:raise SystemExit("insufficient valid samples")
if __name__=="__main__":main()
