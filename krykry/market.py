"""Download point-in-time daily bars from Binance public archives (spot)."""
import csv, io, json, time, zipfile, urllib.request, urllib.parse, urllib.error
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone, timedelta
from collections import Counter
from .settings import DATA, START, END, WARMUP, STABLE, days

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE = "https://data.binance.vision/"
PREFIX = "data/spot/monthly/klines/"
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

def symbols():
    params = {"list-type":"2","prefix":PREFIX,"delimiter":"/"}
    found = set()
    while True:
        root = ET.fromstring(get(BUCKET+"?"+urllib.parse.urlencode(params)))
        for node in root.findall("{*}CommonPrefixes/{*}Prefix"):
            s = node.text.rstrip("/").split("/")[-1]
            base = s[:-4]
            if s.endswith("USDT") and base not in STABLE and not base.endswith(("UP","DOWN","BULL","BEAR")):
                found.add(s)
        token = root.findtext("{*}NextContinuationToken")
        if not token: break
        params["continuation-token"] = token
    if len(found) < 100: raise ValueError("historical catalog too small")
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
                if o>0 and c>0 and q>=0:
                    result[d.isoformat()] = [o,c,q]
    return result

def load_symbol(s):
    out = {}
    d = WARMUP.replace(day=1)
    while d <= END:
        nxt = (d.replace(day=28)+timedelta(days=4)).replace(day=1)
        month = d.strftime("%Y-%m")
        path = PREFIX + f"{s}/1d/{s}-1d-{month}.zip"
        raw = get(BASE+path, missing=True) if nxt <= END else None
        out.update(parse(raw))
        # For a missing monthly file, check daily files only in final month.
        # Historical absent months are reported through coverage.
        if nxt > END:
            for dd in days(max(d,WARMUP), min(END,nxt-timedelta(days=1))):
                out.update(parse(get(BASE+f"data/spot/daily/klines/{s}/1d/{s}-1d-{dd}.zip",missing=True)))
        d = nxt
    return s,out

def main():
    DATA.mkdir(exist_ok=True)
    syms = symbols()
    print("Historical pairs:",len(syms),flush=True)
    market={}
    with ThreadPoolExecutor(max_workers=20) as pool:
        for i,(s,bars) in enumerate(pool.map(load_symbol, syms)):
            if bars: market[s]=bars
            if i%50==0: print("Downloaded",i+1,"/",len(syms),flush=True)
    counts=Counter(d for bars in market.values() for d in bars)
    # End date daily archive can be unavailable on the day itself. Use the last
    # available opening, explicitly shortened, not a fabricated closing.
    available=[d for d in days(START,END) if counts[d]>=100]
    if not available or available[0]!=START.isoformat() or len(available)<350:
        raise RuntimeError("insufficient data coverage")
    actual_end=available[-1]
    if any(counts[d]<100 for d in days(START,date.fromisoformat(actual_end))):
        raise RuntimeError("interior coverage gap")
    meta={"source":"Binance public spot archives","catalog_pairs":len(syms),"pairs_with_data":len(market),
          "start":START.isoformat(),"requested_end":END.isoformat(),"actual_end":actual_end,
          "daily_coverage":dict(sorted(counts.items())),"bars":sum(counts.values())}
    (DATA/"market.json").write_text(json.dumps(market,separators=(",",":")))
    (DATA/"market-meta.json").write_text(json.dumps(meta,indent=2))
    print({k:v for k,v in meta.items() if k!="daily_coverage"})
if __name__=="__main__": main()
