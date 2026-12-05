"""Validate NDAX L2 reconstruction, measure quote churn, never place orders."""
import argparse
import asyncio
import gzip
import json
import math
import statistics
import time
from collections import Counter, deque
from pathlib import Path

from . import ndax_public as ndax
from .market_l2_probe import rows
from .market_passive import trade_rows

class Book:
    def __init__(self):
        self.levels={}
        self.seq=None
        self.ready=False
        self.gaps=0
        self.errors=0
        self.counts=Counter()
    def apply(self,items,snapshot=False):
        if snapshot:
            self.levels={}
            self.seq=None
            self.ready=True
        if not self.ready:return False
        for r in items:
            i,a,p,q,s=r["id"],r["action"],r["price"],r["qty"],r["side"]
            if not math.isfinite(p+q) or p<=0 or q<0 or s not in (0,1) or a not in (0,1,2):
                self.ready=False;self.errors+=1;return False
            if not snapshot and self.seq is not None and i!=self.seq+1:
                self.gaps+=1;self.ready=False;return False
            self.seq=i
            k=(s,p)
            if not snapshot:self.counts[a]+=1
            if a==2 or q==0:
                self.levels.pop(k,None)
            else:self.levels[k]=q
        # Apply complete message atomically, not transient intra-batch states.
        if snapshot and items:self.seq=max(r["id"] for r in items)
        return True
    def top(self,n=5):
        if not self.ready:return None
        bids=sorted(((p,q) for (s,p),q in self.levels.items() if s==0),reverse=True)[:n]
        asks=sorted((p,q) for (s,p),q in self.levels.items() if s==1)[:n]
        if not bids or not asks or bids[0][0]>=asks[0][0]:return None
        return bids,asks

def equivalent(a,b,n=5):
    if a is None or b is None:return False
    for aa,bb in zip(a,b):
        if len(aa)<n or len(bb)<n:return False
        for (p,q),(p2,q2) in zip(aa[:n],bb[:n]):
            if p!=p2 or not math.isclose(q,q2,rel_tol=1e-9,abs_tol=1e-12):return False
    return True

def compare_window(history,current,start,end,rest):
    # Last state at request start + every state received during request.
    before=[x for x in history if x[0]<=start]
    candidates=([before[-1][1]] if before else [])+[b for t,b in history if start<t<=end]
    
    b=([tuple(x) for x in rest["bids"][:5]],[tuple(x) for x in rest["asks"][:5]])
    return {"top5_match":any(equivalent(a,b) for a in candidates),
            "bbo_match":any(a is not None and a[0][0][0]==b[0][0][0] and a[1][0][0]==b[1][0][0] for a in candidates),
            "candidate_states":len(candidates)}

def quantiles(values):
    if not values:return None
    a=sorted(values)
    return {"n":len(a),"p50":statistics.median(a),"p90":a[int(.9*(len(a)-1))],"p99":a[int(.99*(len(a)-1))]}

class Metrics:
    def __init__(self):
        self.last=None;self.since=None
        self.durations=[];self.spreads=[];self.price_changes=0;self.size_changes=0
        self.reversals=0;self.previous_price=None;self.previous_change=None
        self.weighted_spread=0.;self.observed_time=0.
    def observe(self,t,b):
        if b is None:
            self.last=self.since=self.previous_price=self.previous_change=None
            return
        bid,ask=b[0][0],b[1][0]
        p=(bid[0],ask[0])
        spread=20000*(p[1]-p[0])/sum(p)
        if self.last is not None:
            old_t,old_p,old_q,old_spread=self.last
            dt=max(0,t-old_t)
            self.weighted_spread+=dt*old_spread;self.observed_time+=dt
            if p!=old_p:
                self.price_changes+=1
                if self.since is not None:self.durations.append(t-self.since)
                if self.previous_price==p and self.previous_change is not None and t-self.previous_change<=1:self.reversals+=1
                self.previous_price=old_p;self.previous_change=t;self.since=t
            elif (bid[1],ask[1])!=old_q:self.size_changes+=1
        else:self.since=None  # initial spell is left-censored
        self.last=(t,p,(bid[1],ask[1]),spread)
    def report(self):
        return {"bbo_price_changes":self.price_changes,"bbo_size_only_changes":self.size_changes,
                "bbo_residence_seconds_completed":quantiles(self.durations),"reversals_within_1s":self.reversals,
                "time_weighted_spread_bps":self.weighted_spread/self.observed_time if self.observed_time else None,
                "observed_seconds":self.observed_time}

async def collect(symbol,seconds,rawpath):
    from websockets.asyncio.client import connect
    meta=ndax.markets()[symbol];instrument=meta["instrument_id"]
    start=time.monotonic();deadline=start+seconds
    clock=lambda:time.monotonic()-start
    b=Book();metrics=Metrics();hist=deque();checks=[];seen=set();errors=[];messages=Counter()
    first=None;last=None;trade_count=0;trade_cad=0.;max_history=20000
    with gzip.open(rawpath,"wt",encoding="utf-8",compresslevel=3) as out:
        def emit(kind,**kw):
            out.write(json.dumps({"t":clock(),"unix":time.time(),"kind":kind,**kw},allow_nan=False)+"\n")
        async def verify():
            while time.monotonic()<deadline:
                await asyncio.sleep(min(30,max(0,deadline-time.monotonic())))
                if time.monotonic()>=deadline:break
                t0=clock()
                try:
                    rest=await asyncio.to_thread(ndax.book,meta)
                    t1=clock()
                    if t1-t0>3 or not b.ready:
                        checks.append({"skipped":True,"reason":"slow REST or invalid stream"})
                    else:
                        result=compare_window(list(hist),b.top(),t0,t1,rest)
                        checks.append(result);emit("check",start=t0,end=t1,rest=rest,**result)
                except Exception as exc:checks.append({"skipped":True,"reason":str(exc)})
        async def stream():
            nonlocal first,last,trade_count,trade_cad
            try:
                async with connect("wss://api.ndax.io/WSGateway/",open_timeout=15,ping_interval=10,ping_timeout=10) as ws:
                    for i,name,params in ((2,"SubscribeLevel2",{"Depth":50}),(4,"SubscribeTrades",{"IncludeLastCount":1})):
                        await ws.send(json.dumps({"m":0,"i":i,"n":name,"o":json.dumps({"OMSId":1,"InstrumentId":instrument,**params})}))
                    while time.monotonic()<deadline:
                        try:msg=json.loads(await asyncio.wait_for(ws.recv(),timeout=max(.01,deadline-time.monotonic())))
                        except asyncio.TimeoutError:break
                        t=clock();name=msg.get("n","unknown");messages[name]+=1
                        emit("message",message=msg)
                        if name in ("SubscribeLevel2","Level2UpdateEvent"):
                            data=rows(msg,instrument)
                            if not b.apply(data,snapshot=name=="SubscribeLevel2"):
                                metrics.observe(t,None)
                                errors.append("invalid or noncontiguous L2 stream")
                                break
                            top=b.top()
                            if top is not None:
                                if first is None:first=t
                                last=t
                            metrics.observe(t,top)
                            if not hist or hist[-1][1]!=top:hist.append((t,top))
                            while len(hist)>max_history or (len(hist)>1 and hist[1][0]<t-5):hist.popleft()
                        for tr in trade_rows(msg,instrument):
                            if tr["id"] not in seen:
                                seen.add(tr["id"]);trade_count+=1;trade_cad+=tr["price"]*tr["qty"]
            except Exception as exc:errors.append(str(exc))
        tasks=[asyncio.create_task(stream()),asyncio.create_task(verify())]
        await tasks[0]
        tasks[1].cancel()
        await asyncio.gather(tasks[1],return_exceptions=True)
        if b.ready and b.top() is not None and last is not None and not errors:metrics.observe(clock(),b.top())
    valid=[x for x in checks if not x.get("skipped")]
    matched=sum(x["top5_match"] for x in valid)
    ratio=matched/len(valid) if valid else None
    report={"symbol":symbol,"duration_s":clock(),"messages":dict(messages),"l2_actions":dict(b.counts),
            "sequence_gaps":b.gaps,"parse_errors":b.errors,"errors":errors,
            "rest_checks":len(valid),"rest_skips":len(checks)-len(valid),
            "top5_matches":matched,"top5_match_ratio":ratio,"bbo_matches":sum(x["bbo_match"] for x in valid),
            "reconstruction_gate":bool(len(valid)>=10 and ratio>=.9 and not errors and not b.gaps and not b.errors),
            "trade_count":trade_count,"trade_notional_cad":trade_cad,
            **metrics.report(),
            "limitations":"L2 aggregated by side and price; no individual participant or queue identification. Snapshot match within request window is approximate. Completed quote spells exclude left-censored initial and right-censored final spells. Trade count is received public prints, not guaranteed completeness. No simulated or real trades."}
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--symbol",required=True);p.add_argument("--seconds",type=int,default=3600)
    a=p.parse_args()
    r=asyncio.run(collect(a.symbol,a.seconds,Path("l2-live.jsonl.gz")))
    Path("l2-live-report.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps(r,allow_nan=False))
    if not r["reconstruction_gate"]:raise SystemExit("Reconstruction gate not met")
if __name__=="__main__":main()
