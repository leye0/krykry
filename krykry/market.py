"""Download point-in-time daily bars from Binance public archives (spot)."""
import argparse, csv, io, json, time, math, zipfile, urllib.request, urllib.parse, urllib.error
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone, timedelta
from collections import Counter
from .settings import DATA, START, END, WARMUP, STABLE, days
from .storage import atomic_bytes, atomic_json, market_ready, digest

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE = "https://data.binance.vision/"
PREFIX = "data/spot/monthly/klines/"
def archive_url(key):
    return BASE+urllib.parse.quote(key,safe="/")

def get(url, missing=False):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"KryKry-research/1.0"}), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if missing and e.code == 404: return None
            if e.code not in (429,500,502,503,504): raise
        except (OSError, TimeoutError):
            if i == 3: raise
        time.sleep(2**i)
    raise RuntimeError("request retries exhausted: " + url)

def listing(prefix, delimiter=None):
    params={"list-type":"2","prefix":prefix}
    if delimiter: params["delimiter"]=delimiter
    while True:
        root=ET.fromstring(get(BUCKET+"?"+urllib.parse.urlencode(params)))
        if root.tag.split("}")[-1]!="ListBucketResult":
            raise ValueError("unexpected archive catalog schema")
        for node in root.findall("{*}CommonPrefixes/{*}Prefix"): yield node.text
        for node in root.findall("{*}Contents/{*}Key"): yield node.text
        token=root.findtext("{*}NextContinuationToken")
        if not token:
            if root.findtext("{*}IsTruncated")=="true": raise ValueError("truncated catalog without token")
            break
        params["continuation-token"]=token

def symbols():
    found=set()
    for prefix in (PREFIX,"data/spot/daily/klines/"):
        for key in listing(prefix,"/"):
            s=key.rstrip("/").split("/")[-1]
            base=s[:-4]
            if s.endswith("USDT") and base not in STABLE and not base.endswith(("UP","DOWN","BULL","BEAR")):
                found.add(s)
    if len(found)<100: raise ValueError("historical catalog too small")
    return sorted(found)

def parse(raw):
    result = {}
    if raw is None: return result
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if not name.endswith(".csv"): continue
            for row in csv.reader(io.StringIO(z.read(name).decode("utf-8-sig"))):
                if not row or not row[0].isdigit(): continue
                ts = int(row[0])
                ts = ts / (1e6 if ts > 1e14 else 1e3)
                d = datetime.fromtimestamp(ts, timezone.utc).date()
                if not WARMUP <= d <= END: continue
                o,c,q = float(row[1]), float(row[4]), float(row[7])
                if all(math.isfinite(x) for x in (o,c,q)) and o>0 and c>0 and q>=0:
                    result[d.isoformat()] = [o,c,q]
    return result

def archive_blob(key):
    path=DATA/"market-blobs"/(digest(key)+".zip")
    if path.exists(): return path.read_bytes()
    raw=get(archive_url(key),missing=True)
    if raw is not None:
        parse(raw)  # validate before checkpointing
        atomic_bytes(path,raw)
    return raw

def load_symbol(s):
    out={}
    wanted=set(days(WARMUP,END))
    months={dd[:7] for dd in wanted}
    prefix=PREFIX+f"{s}/1d/"
    monthly={key[-11:-4]:key for key in listing(prefix) if key.endswith(".zip")}
    for month in sorted(months & monthly.keys()):
        raw=archive_blob(monthly[month])
        if raw is None: raise RuntimeError("listed file disappeared: "+monthly[month])
        out.update(parse(raw))
    # Find daily files for ALL incomplete months, including last month when
    # its monthly archive is not published yet and pairs introduced recently.
    missing=wanted-out.keys()
    for year in sorted({dd[:4] for dd in missing}):
        p=f"data/spot/daily/klines/{s}/1d/{s}-1d-{year}"
        for key in listing(p):
            if key.endswith(".zip") and key[-14:-4] in missing:
                raw=archive_blob(key)
                if raw is None: raise RuntimeError("listed daily file disappeared: "+key)
                out.update(parse(raw))
    return s,out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--acquire",action="store_true")
    args=p.parse_args()
    DATA.mkdir(exist_ok=True)
    if market_ready(DATA):
        print("Market: frozen snapshot reused; zero source requests")
        return
    if not args.acquire: raise SystemExit("No valid frozen market snapshot; explicit --acquire required")
    syms = symbols()
    print("Historical pairs:",len(syms),flush=True)
    market={}
    with ThreadPoolExecutor(max_workers=20) as pool:
        futures=[pool.submit(load_symbol,s) for s in syms]
        for i,future in enumerate(as_completed(futures)):
            s,bars=future.result()
            if bars: market[s]=bars
            if i%50==0: print("Downloaded",i+1,"/",len(syms),flush=True)
    counts=Counter(d for bars in market.values() for d in bars)
    # End date daily archive can be unavailable on the day itself. Use the last
    # available opening, explicitly shortened, not a fabricated closing.
    available=[d for d in days(START,END) if counts[d]>=100]
    if not available or available[0]!=START.isoformat() or len(available)<350 or (END-date.fromisoformat(available[-1])).days>3:
        raise RuntimeError("insufficient data coverage")
    actual_end=available[-1]
    # Check major pair continuity and market-wide sudden coverage loss.
    expected=list(days(START,date.fromisoformat(actual_end)))
    if any(d not in market.get("BTCUSDT",{}) for d in expected): raise RuntimeError("BTC coverage gap")
    for i,d in enumerate(expected[7:],7):
        baseline=sorted(counts[k] for k in expected[i-7:i])[3]
        if counts[d]<0.8*baseline: raise RuntimeError("market-wide coverage collapse on "+d)
    if any(counts[d]<100 for d in days(START,date.fromisoformat(actual_end))):
        raise RuntimeError("interior coverage gap")
    meta={"source":"Binance public spot archives","catalog_pairs":len(syms),"pairs_with_data":len(market),
          "start":START.isoformat(),"requested_end":END.isoformat(),"actual_end":actual_end,
          "daily_coverage":dict(sorted(counts.items())),"bars":sum(counts.values())}
    atomic_json(DATA/"market.json",market)
    atomic_json(DATA/"market-meta.json",meta)
    print({k:v for k,v in meta.items() if k!="daily_coverage"})
if __name__=="__main__": main()
