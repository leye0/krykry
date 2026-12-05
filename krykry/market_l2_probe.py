"""Inspect public NDAX L2 semantics before trusting a reconstructed queue."""
import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from . import ndax_public as ndax

def rows(msg,instrument):
    if msg.get("n") not in ("SubscribeLevel2","Level2UpdateEvent"):return []
    raw=msg["o"]
    if isinstance(raw,str):raw=json.loads(raw)
    if not isinstance(raw,list):raise ValueError("expected L2 list")
    result=[]
    for r in raw:
        if isinstance(r,dict):r=[r[str(i)] for i in range(10)]
        if len(r)<10 or int(r[7])!=instrument:raise ValueError("invalid instrument or L2 row")
        result.append({"id":int(r[0]),"ts":int(r[2]),"action":int(r[3]),"order_id":int(r[5]),"price":float(r[6]),"qty":float(r[8]),"side":int(r[9])})
    return result

async def probe(symbol,seconds,path):
    from websockets.asyncio.client import connect
    meta=ndax.markets()[symbol];instrument=meta["instrument_id"]
    start=time.monotonic();deadline=start+seconds
    counts=Counter();actions=Counter();ids=[];orders=set();errors=[]
    first_snapshot=None;update_rows=0
    with path.open("w") as f:
        async with connect("wss://api.ndax.io/WSGateway/",open_timeout=15) as ws:
            await ws.send(json.dumps({"m":0,"i":2,"n":"SubscribeLevel2","o":json.dumps({"OMSId":1,"InstrumentId":instrument,"Depth":50})}))
            while time.monotonic()<deadline:
                try:msg=json.loads(await asyncio.wait_for(ws.recv(),timeout=max(.01,deadline-time.monotonic())))
                except asyncio.TimeoutError:break
                name=msg.get("n","unknown");counts[name]+=1
                f.write(json.dumps({"t":time.monotonic()-start,"unix":time.time(),"message":msg})+"\n")
                try:
                    items=rows(msg,instrument)
                    if name=="SubscribeLevel2" and first_snapshot is None:
                        first_snapshot={"n":len(items),"unique_price_side":len({(r["price"],r["side"]) for r in items}),"nonzero_order_ids":sum(r["order_id"]!=0 for r in items)}
                    if name=="Level2UpdateEvent":
                        update_rows+=len(items)
                        for r in items:
                            actions[r["action"]]+=1;ids.append(r["id"])
                            if r["order_id"]:orders.add(r["order_id"])
                except Exception as exc:errors.append(str(exc))
    gaps=Counter(b-a for a,b in zip(ids,ids[1:]))
    return {"symbol":symbol,"messages":dict(counts),"snapshot":first_snapshot,"update_rows":update_rows,"actions":dict(actions),"nonzero_unique_update_order_ids":len(orders),"update_id_deltas":dict(gaps.most_common(20)),"errors":errors,"interpretation":"Diagnostics only: sequence IDs may be global; gaps do not alone prove packet loss. Do not infer queue ordering from this probe."}

def main():
    p=argparse.ArgumentParser();p.add_argument("--symbol",default="BTC");p.add_argument("--seconds",type=int,default=90);a=p.parse_args()
    r=asyncio.run(probe(a.symbol,a.seconds,Path("l2-events.jsonl")))
    Path("l2-report.json").write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r))
    if not r["snapshot"] or not r["update_rows"] or r["errors"]:raise SystemExit("L2 semantics need review")
if __name__=="__main__":main()
