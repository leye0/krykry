"""Read-only NDAX CAD execution venue; no auth or order endpoints."""
import json,math,urllib.request,urllib.parse
from datetime import datetime,timezone
from decimal import Decimal,ROUND_DOWN
from .settings import STABLE
FEE=.002
VENUE="ndax_cad"
def get(path,params):
    if path not in ("GetInstruments","GetL2Snapshot","GetTickerHistory"):raise ValueError("public market data only")
    url="https://api.ndax.io:8443/AP/"+path+"?"+urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"KryKry-paper/2.0"}),timeout=25) as r:return json.load(r)
def markets(raw=None):
    raw=get("GetInstruments",{"OMSId":1}) if raw is None else raw
    if not isinstance(raw,list):raise ValueError("invalid catalog")
    groups={}
    for a in raw:
        x={k.lower():v for k,v in a.items()}
        s=str(x.get("product1symbol","")).upper()
        if x.get("product2symbol")!="CAD" or x.get("sessionstatus") not in (1,"Running","Open","Trading"):continue
        if x.get("instrumenttype",1) not in (1,"Standard"):continue
        if not s.isalnum() or s in STABLE or s in ("USD","CAD","EUR","AUD","GBP","JPY","CHF","XAUT","PAXG"):continue
        try:
            step=Decimal(str(x["quantityincrement"]))
            if not step.is_finite() or step<=0:continue
            qty=float(x.get("minimumquantity") or x.get("minquantity") or step)
            cost=float(x.get("minimumnotional") or x.get("minimumorderamount") or 0)
            if not math.isfinite(qty+cost) or qty<0 or cost<0:continue
            pair={"venue":VENUE,"instrument_id":int(x["instrumentid"]),"name":x["symbol"],"step":str(step),"decimals":max(0,-step.normalize().as_tuple().exponent),"min_qty":max(qty,float(step)),"min_cost":max(5.,cost),"minimum_source":"catalog fields if present + assumed CAD 5 floor"}
        except (KeyError,ValueError,ArithmeticError,TypeError):continue
        groups.setdefault(s,[]).append(pair)
    out={}
    for s,items in groups.items():
        # Deduplicate exact rows; prefer unique canonical CAD symbol, otherwise
        # exclude ambiguous instruments rather than guessing an instrument ID.
        unique={p["instrument_id"]:p for p in items}
        canonical=[p for p in unique.values() if str(p["name"]).upper().replace("/","").replace("-","").replace("_","")==s+"CAD"]
        if len(unique)==1:out[s]=next(iter(unique.values()))
        elif len(canonical)==1:out[s]=canonical[0]
        else:print("NDAX ambiguous market excluded",s,[(p["name"],p["instrument_id"]) for p in unique.values()],flush=True)
    if "BTC" not in out:raise ValueError("BTC/CAD not in valid catalog")
    return out
def floor_step(q,step):
    d=Decimal(str(step))
    if not d.is_finite() or d<=0:raise ValueError("invalid step")
    return float((Decimal(str(q))/d).to_integral_value(rounding=ROUND_DOWN)*d)
def parse_book(rows,instrument_id):
    if not isinstance(rows,list):raise ValueError("invalid snapshot")
    out={"bids":[],"asks":[]};seen=set()
    for r in rows:
        if not isinstance(r,list) or len(r)<10 or int(r[7])!=instrument_id or r[9] not in (0,1):raise ValueError("invalid L2 row/instrument")
        p,q=float(r[6]),float(r[8])
        if not math.isfinite(p+q) or p<=0 or q<0:raise ValueError("invalid price/quantity")
        if not q:continue
        key=(r[9],p)
        if key in seen:raise ValueError("duplicate price level; cannot safely sum depth")
        seen.add(key);out["bids" if r[9]==0 else "asks"].append([p,q])
    out["bids"].sort(reverse=True);out["asks"].sort()
    if not out["bids"] or not out["asks"] or out["bids"][0][0]>=out["asks"][0][0]:raise ValueError("empty or crossed book")
    out.update(venue=VENUE,instrument_id=instrument_id,observed_at=datetime.now(timezone.utc).isoformat())
    return out
def book(pair):
    i=pair["instrument_id"]
    return parse_book(get("GetL2Snapshot",{"OMSId":1,"InstrumentId":i,"Depth":50}),i)
