"""Acquisition only: disjoint frozen historical shards, no strategy execution."""
import argparse,json,math,csv,io,zipfile
from datetime import date,datetime,timezone,timedelta
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from . import market
from .news import fetch_day,publication,normalize
from .settings import DATA,WARMUP,START,days
from .storage import atomic_json,atomic_bytes,digest

def bounds(year,kind):
    start=date(year,1,1)
    last=date(year,12,31)
    cutoff=(WARMUP if kind=="market" else START)-timedelta(days=1)
    return start,min(last,cutoff)

def parse(raw,start,end):
    out={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if not name.endswith(".csv"): continue
            for row in csv.reader(io.StringIO(z.read(name).decode("utf-8-sig"))):
                if not row or not row[0].isdigit(): continue
                ts=int(row[0]); dt=datetime.fromtimestamp(ts/(1e6 if ts>1e14 else 1e3),timezone.utc).date()
                if not start<=dt<=end: continue
                o,c,q=float(row[1]),float(row[4]),float(row[7])
                if not all(math.isfinite(x) for x in (o,c,q)) or min(o,c)<=0 or q<0:
                    raise ValueError("invalid archive bar")
                out[dt.isoformat()]=[o,c,q]
    return out

def load_symbol(symbol, start, end, root):
    record=root/"pairs"/(digest(symbol)+".json")
    if record.exists():
        p=json.loads(record.read_text())
        if p["symbol"]!=symbol or p["start"]!=start.isoformat() or p["end"]!=end.isoformat(): raise ValueError("invalid checkpoint")
        return symbol,p["bars"],False
    wanted=set(days(start,end)); out={}
    prefix=market.PREFIX+f"{symbol}/1d/"
    monthly={k[-11:-4]:k for k in market.listing(prefix) if k.endswith(".zip")}
    # Only download monthly files completely inside the missing interval.
    # The boundary in October 2025 is acquired via daily files.
    for month in sorted({d[:7] for d in wanted} & monthly.keys()):
        first=date.fromisoformat(month+"-01")
        nextmonth=(first.replace(day=28)+timedelta(days=4)).replace(day=1)
        if first<start or nextmonth-timedelta(days=1)>end: continue
        key=monthly[month]
        out.update(parse(blob(key,root),start,end))
    missing=wanted-out.keys()
    if missing:
        prefix=f"data/spot/daily/klines/{symbol}/1d/{symbol}-1d-{start.year}"
        for key in market.listing(prefix):
            if key.endswith(".zip") and key[-14:-4] in missing:
                out.update(parse(blob(key,root),start,end))
    atomic_json(record,{"symbol":symbol,"start":start.isoformat(),"end":end.isoformat(),"bars":out})
    return symbol,out,True

def blob(key,root):
    path=root/"blobs"/(digest(key)+".zip")
    if path.exists(): return path.read_bytes()
    raw=market.get(market.archive_url(key),missing=True)
    if raw is None: raise RuntimeError("listed archive missing: "+key)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if not any(n.endswith(".csv") for n in z.namelist()) or z.testzip() is not None: raise ValueError("invalid archive")
    atomic_bytes(path,raw)
    return raw

def acquire_market(year,root):
    start,end=bounds(year,"market")
    manifest=root/"manifest.json"
    if manifest.exists():
        m=json.loads(manifest.read_text())
        if m.get("complete") and (root/"market.json").exists():
            if digest(json.loads((root/"market.json").read_text()))!=m.get("sha256"): raise ValueError("snapshot hash mismatch")
            print("Already complete: zero source requests",flush=True); return
    catalog=root/"catalog.json"
    if catalog.exists(): syms=json.loads(catalog.read_text())
    else:
        syms=market.symbols(); atomic_json(catalog,syms)
    result={}; new=0; failures=[]
    with ThreadPoolExecutor(max_workers=20) as pool:
        futures={pool.submit(load_symbol,s,start,end,root):s for s in syms}
        for i,fut in enumerate(as_completed(futures),1):
            try:
                s,bars,downloaded=fut.result()
                new+=downloaded
                if bars: result[s]=bars
            except Exception as e:
                failures.append({"symbol":futures[fut],"error":str(e)[:300]})
            if i%50==0 or i==len(syms): print(f"{year}: {i}/{len(syms)}, new={new}, failures={len(failures)}",flush=True)
    counts=Counter(d for bars in result.values() for d in bars)
    missing=[d for d in days(start,end) if counts[d]<100 or d not in result.get("BTCUSDT",{})]
    complete=not failures and not missing
    atomic_json(root/"market.json",result)
    m={"kind":"market","year":year,"start":start.isoformat(),"end":end.isoformat(),"catalog_pairs":len(syms),
       "pairs_with_data":len(result),"bars":sum(counts.values()),"daily_coverage":dict(sorted(counts.items())),
       "missing_days":missing,"failures":failures,"new_pairs":new,"complete":complete,"sha256":digest(result)}
    atomic_json(manifest,m)
    print(f"MARKET {year}: bars={m['bars']} pairs={len(result)} missing_days={len(missing)} failures={len(failures)}",flush=True)
    if not complete: raise RuntimeError("incomplete shard; saved checkpoints can be resumed")

def acquire_news(year,root):
    start,end=bounds(year,"news"); records=root/"days"; records.mkdir(parents=True,exist_ok=True)
    failures=[]; new=0; reused=0; scored=0; articles=0; empty=0; truncated=[]; hashes={}
    import time
    for i,d in enumerate(days(start,end),1):
        try:
            items,downloaded=fetch_day(d,records,True)
            new+=downloaded; reused+=not downloaded
            hashes[d]=digest(items)
            valid=[a for a in items if publication(a)==d]
            articles+=len(valid); empty+=not valid
            scored+=any(normalize(a) for a in valid)
            if len(items)>=100: truncated.append(d)
        except Exception as e:
            failures.append({"date":d,"error":str(e)[:300]})
            time.sleep(1.1)
            if len(failures)>=10 and not hashes: break
        if i%30==0: print(f"NEWS {year}: {i} days checked, downloaded={new}, reused={reused}, failures={len(failures)}",flush=True)
    missing=[d for d in days(start,end) if d not in hashes]
    atomic_json(root/"manifest.json",{"kind":"news","year":year,"start":start.isoformat(),"end":end.isoformat(),
        "saved_days":len(hashes),"missing_days":missing,"failures":failures,"scored_publication_days":scored,
        "empty_days":empty,"articles":articles,"possibly_truncated_days":truncated,
        "downloaded_days":new,"reused_days":reused,"complete":not missing,"sha256":digest(hashes)})
    print(f"NEWS {year}: saved={len(hashes)} new={new} reused={reused} articles={articles} scored_days={scored} empty={empty} missing={len(missing)}",flush=True)
    if missing: raise RuntimeError("incomplete shard; saved checkpoints can be resumed")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("market","news"))
    p.add_argument("year",type=int,choices=(2023,2024,2025))
    a=p.parse_args(); root=DATA/"history"/a.kind/str(a.year); root.mkdir(parents=True,exist_ok=True)
    (acquire_market if a.kind=="market" else acquire_news)(a.year,root)
if __name__=="__main__": main()
