"""Read-only market discovery. No keys, orders, transfers or real trading."""
import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from . import ndax_public as ndax

# Published entry-tier fees, conservative for Kraken special fee pairs.
FEES = {"kraken": (0.004, 0.008), "ndax": (0.002, 0.002)}

def now():
    return datetime.now(timezone.utc).isoformat()

def kraken(endpoint, **params):
    if endpoint not in {"AssetPairs", "Ticker", "Depth"}:
        raise ValueError("read-only endpoints")
    url = "https://api.kraken.com/0/public/" + endpoint + "?" + urlencode(params)
    with urlopen(Request(url, headers={"User-Agent":"KryKry-research/1.0"}), timeout=20) as response:
        payload = json.load(response)
    if payload.get("error"):
        raise ValueError(str(payload["error"]))
    return payload["result"]

def positive(x):
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError("nonpositive or nonfinite market data")
    return x

def spread(bid, ask, maker):
    bid, ask = positive(bid), positive(ask)
    if bid >= ask:
        raise ValueError("crossed book")
    return {"spread_bps": 10000*(ask-bid)/((bid+ask)/2),
            "passive_ceiling_bps": 10000*(ask*(1-maker)/(bid*(1+maker))-1)}

def fill(levels, quantity):
    left, total = quantity, 0.
    for price, size, *_ in levels:
        price, size = positive(price), positive(size)
        take = min(left, size)
        total += take*price
        left -= take
        if left <= quantity*1e-10:
            return total
    return None

def quantity_for_cash(asks, cash):
    quantity = 0.
    for price, size, *_ in asks:
        price, size = positive(price), positive(size)
        take = min(size, cash/price)
        quantity += take
        cash -= take*price
        if cash <= 1e-9:
            return quantity
    return None

def crossing(buy, sell, budget):
    # Half of total capital held in CAD at buyer, half in base asset at seller.
    # Seller inventory valued at its best ask, not assumed to be free.
    buy_fee, sell_fee = FEES[buy["venue"]][1], FEES[sell["venue"]][1]
    cash = budget/2
    q = quantity_for_cash(buy["asks"], cash/(1+buy_fee))
    if q is None:
        return None
    q = min(q, cash/(sell["asks"][0][0]*(1+sell_fee)))
    # Floor to the coarser known decimal quantity increment, then check both.
    from decimal import Decimal, ROUND_DOWN
    steps = [Decimal(str(x["step"])) for x in (buy,sell)]
    step = max(steps)
    if step % min(steps):
        return None
    q = float((Decimal(str(q))/step).to_integral_value(rounding=ROUND_DOWN)*step)
    if q <= 0 or any(q < x["min_qty"] for x in (buy,sell)):
        return None
    a, b = fill(buy["asks"], q), fill(sell["bids"], q)
    if a is None or b is None or a < buy["min_cost"] or b < sell["min_cost"]:
        return None
    cost, proceeds = a*(1+buy_fee), b*(1-sell_fee)
    if cost > cash+1e-8:
        return None
    return {"buy":buy["venue"],"sell":sell["venue"],"quantity":q,
            "buy_cad":cost,"sell_cad":proceeds,"net_cad_before_rebalance":proceeds-cost,
            "net_bps":10000*(proceeds/cost-1),
            "requires_prefunded_inventory":True,
            "snapshot_skew_seconds":abs((datetime.fromisoformat(buy["observed_at"])-datetime.fromisoformat(sell["observed_at"])).total_seconds())}

def kbook(key, meta):
    raw = kraken("Depth",pair=key,count=25)
    if len(raw)!=1:
        raise ValueError("ambiguous Kraken book")
    data = next(iter(raw.values()))
    b = sorted([[positive(p),positive(q)] for p,q,*_ in data["bids"]], reverse=True)
    a = sorted([[positive(p),positive(q)] for p,q,*_ in data["asks"]])
    spread(b[0][0],a[0][0],FEES["kraken"][0])
    return {"venue":"kraken","bids":b,"asks":a,"observed_at":now(),
            "step":str(10**(-int(meta["lot_decimals"]))),
            "min_qty":positive(meta["ordermin"]),"min_cost":positive(meta["costmin"])}

def scan(budget=50., limit=25):
    report = {"observed_at":now(),"capital_cad":budget,"fees":FEES,
              "ticker_candidates":[],"cad_books":[],"crossings":[],"errors":[],
              "disclaimer":"Snapshots only. Passive spread is a ceiling, not a fill or profit forecast. No rebalance, network, FX or adverse-selection costs included. No orders."}
    catalog, tickers, nm = {}, {}, {}
    try:
        catalog = kraken("AssetPairs",country_code="CA")
        tickers = kraken("Ticker")
    except Exception as exc:
        report["errors"].append({"venue":"kraken","error":str(exc)})
    try:
        nm = ndax.markets()
    except Exception as exc:
        report["errors"].append({"venue":"ndax","error":str(exc)})
    cad = {}
    for key, meta in catalog.items():
        try:
            name = meta["wsname"]
            base, quote = name.split("/")
            if meta.get("status") != "online":
                continue
            t = tickers[key]
            s = spread(t["b"][0],t["a"][0],FEES["kraken"][0])
            volume = float(t["v"][1])*float(t["p"][1])
            row = dict(pair=name,quote=quote,venue="kraken",trades_24h=int(t["t"][1]),quote_volume_24h=volume,**s)
            report["ticker_candidates"].append(row)
            if quote == "CAD":
                cad["BTC" if base=="XBT" else base] = (key,meta,row)
        except (KeyError,ValueError,TypeError,IndexError):
            continue
    report["ticker_candidates"].sort(key=lambda x:x["passive_ceiling_bps"],reverse=True)
    # Include common instruments first, then broad NDAX coverage, then Kraken CAD.
    common = sorted(set(cad)&set(nm),key=lambda x:cad[x][2]["passive_ceiling_bps"],reverse=True)
    symbols = (common + sorted(set(nm)-set(common)) + sorted(set(cad)-set(common)-set(nm)))[:limit]
    for symbol in symbols:
        books = {}
        for venue in ("ndax","kraken"):
            try:
                if venue=="ndax" and symbol in nm:
                    p=nm[symbol]
                    books[venue] = {**ndax.book(p),**{k:p[k] for k in ("step","min_qty","min_cost")},"venue":venue}
                elif venue=="kraken" and symbol in cad:
                    key,meta,_ = cad[symbol]
                    books[venue] = kbook(key,meta)
                else:
                    continue
                book=books[venue]
                bid,ask=book["bids"][0][0],book["asks"][0][0]
                report["cad_books"].append({"symbol":symbol,"venue":venue,"observed_at":book["observed_at"],
                    "bid":bid,"ask":ask,"bid_top_cad":bid*book["bids"][0][1],"ask_top_cad":ask*book["asks"][0][1],
                    **spread(bid,ask,FEES[venue][0])})
            except Exception as exc:
                books.pop(venue,None)
                report["errors"].append({"symbol":symbol,"venue":venue,"error":str(exc)})
            finally:
                time.sleep(1)
        if len(books)==2:
            for a,b in (("ndax","kraken"),("kraken","ndax")):
                try:
                    r=crossing(books[a],books[b],budget)
                    if r:
                        report["crossings"].append({"symbol":symbol,**r,"stale_pair":r["snapshot_skew_seconds"]>5})
                except Exception as exc:
                    report["errors"].append({"symbol":symbol,"error":str(exc)})
    report["cad_books"].sort(key=lambda x:x["passive_ceiling_bps"],reverse=True)
    report["crossings"].sort(key=lambda x:x["net_cad_before_rebalance"],reverse=True)
    report["counts"]={"tickers":len(report["ticker_candidates"]),"cad_books":len(report["cad_books"]),"crossings":len(report["crossings"])}
    report["finished_at"]=now()
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--capital",type=float,default=50)
    p.add_argument("--limit",type=int,default=25)
    p.add_argument("--output",default="market-discovery.json")
    a=p.parse_args()
    if not math.isfinite(a.capital) or a.capital<=0 or a.limit<1:
        p.error("positive capital and limit required")
    report=scan(a.capital,a.limit)
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"counts":report["counts"],"best_spreads":report["cad_books"][:10],"best_crossings":report["crossings"][:10],"errors":report["errors"][:10]},indent=2))
    if not report["cad_books"] and not report["ticker_candidates"]:
        raise SystemExit("No observations; inspect errors")

if __name__=="__main__":
    main()
