"""Acquisition only: disjoint frozen historical shards, no strategy execution."""
import argparse,json,math,csv,io,zipfile,time,urllib.request,urllib.error
from email.utils import parsedate_to_datetime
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

def market_gaps(counts,btc,start,end):
    """Earlier exchange universe was smaller; still detect abrupt coverage collapse."""
    expected=list(days(start,end)); floor=25 if start.year==2020 else 100
    missing=[]
    for i,d in enumerate(expected):
        baseline=sorted(counts[k] for k in expected[max(0,i-7):i])
        collapse=start.year<=2022 and len(baseline)>=7 and counts[d]<.8*baseline[len(baseline)//2]
        if counts[d]<floor or d not in btc or collapse:missing.append(d)
    return missing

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
    missing=market_gaps(counts,result.get("BTCUSDT",{}),start,end)
    complete=not failures and not missing
    atomic_json(root/"market.json",result)
    m={"kind":"market","year":year,"start":start.isoformat(),"end":end.isoformat(),"catalog_pairs":len(syms),
       "pairs_with_data":len(result),"minimum_daily_pairs":min((counts[d] for d in days(start,end)),default=0),"coverage_floor":25 if year==2020 else 100,"bars":sum(counts.values()),"daily_coverage":dict(sorted(counts.items())),
       "missing_days":missing,"failures":failures,"new_pairs":new,"complete":complete,"sha256":digest(result)}
    atomic_json(manifest,m)
    print(f"MARKET {year}: bars={m['bars']} pairs={len(result)} missing_days={len(missing)} failures={len(failures)}",flush=True)
    if not complete: raise RuntimeError("incomplete shard; saved checkpoints can be resumed")

def news_get(url):
    # One request per attempt: retry policy belongs to the resumable coordinator.
    req=urllib.request.Request(url,headers={"User-Agent":"KryKry-research/1.1"})
    with urllib.request.urlopen(req,timeout=25) as r: return r.read()

def retry_delay(error):
    if isinstance(error,urllib.error.HTTPError):
        v=error.headers.get("Retry-After") if error.headers else None
        if v:
            try: seconds=float(v)
            except ValueError:
                try: seconds=(parsedate_to_datetime(v)-datetime.now(timezone.utc)).total_seconds()
                except (ValueError,TypeError,OverflowError): seconds=0
            # Do not hammer a provider that requests a longer wait.
            return max(1.,seconds)
        if error.code==429: return 60.
        if error.code in (500,502,503,504): return 5.
    return 1.1

def acquire_news(year,root,rounds=4,sleeper=time.sleep,getter=news_get,clock=time.monotonic,max_seconds=2400):
    start,end=bounds(year,"news"); records=root/"days"; records.mkdir(parents=True,exist_ok=True)
    wanted=list(days(start,end)); saved={}; failures={}; attempts=Counter(); new=0
    deadline=clock()+max_seconds
    # Inventory existing records first. A bad saved record is never silently
    # overwritten; report it separately and let the operator restore a backup.
    for d in wanted:
        try:
            items,_=fetch_day(d,records,False)
            if items is not None: saved[d]=items
        except Exception as e:
            failures[d]={"date":d,"error":str(e)[:300],"type":type(e).__name__,"cached_invalid":True}
    reused=len(saved)
    def manifest():
        hashes={d:digest(items) for d,items in sorted(saved.items())}
        articles=0; empty=0; scored=0; truncated=[]
        for d,items in saved.items():
            valid=[a for a in items if publication(a)==d]
            articles+=len(valid); empty+=not valid
            scored+=any(normalize(a) for a in valid)
            if len(items)>=100: truncated.append(d)
        missing=[d for d in wanted if d not in saved]
        m={"kind":"news","year":year,"start":start.isoformat(),"end":end.isoformat(),
           "saved_days":len(saved),"missing_days":missing,"failures":[failures[d] for d in missing if d in failures],
           "scored_publication_days":scored,"empty_days":empty,"articles":articles,
           "possibly_truncated_days":sorted(truncated),"downloaded_days":new,"reused_days":reused,
           "complete":not missing,"sha256":digest(hashes),"attempts":dict(attempts)}
        atomic_json(root/"manifest.json",m)
        return m
    print(f"NEWS {year}: restored={reused}/{len(wanted)}, only {len(wanted)-reused} missing dates eligible",flush=True)
    manifest()
    stopped=False
    for round_no in range(1,rounds+1):
        pending=[d for d in wanted if d not in saved and not failures.get(d,{}).get("cached_invalid")]
        if not pending or stopped: break
        if round_no>1:
            pause=15*(2**(round_no-2))
            if clock()+pause>=deadline: break
            print(f"NEWS {year}: retry pass {round_no}, {len(pending)} missing dates, cooldown={pause}s",flush=True)
            sleeper(pause)
        consecutive=0
        for i,d in enumerate(pending,1):
            if clock()+30>=deadline: stopped=True; break
            attempts[d]+=1
            try:
                items,downloaded=fetch_day(d,records,True,getter,sleeper)
                saved[d]=items; new+=downloaded; failures.pop(d,None); consecutive=0
            except Exception as e:
                consecutive+=1
                delay=retry_delay(e)
                failures[d]={"date":d,"error":str(e)[:300],"type":type(e).__name__,"attempts":attempts[d]}
                if isinstance(e,urllib.error.HTTPError): failures[d]["http_status"]=e.code
                print(f"NEWS {year}: {d} attempt={attempts[d]} {type(e).__name__}: {str(e)[:300]}",flush=True)
                if consecutive>=3: delay=max(delay,30.)
                if clock()+delay+30>=deadline:
                    stopped=True; break
                sleeper(delay)
                if consecutive>=5:
                    print(f"NEWS {year}: circuit breaker; deferring remaining dates to next pass",flush=True)
                    break
            if i%30==0:
                print(f"NEWS {year}: saved={len(saved)}/{len(wanted)} new={new} pass={round_no}",flush=True)
                manifest()
        manifest()
    m=manifest()
    print(f"NEWS {year}: saved={m['saved_days']} new={new} reused={reused} articles={m['articles']} scored_days={m['scored_publication_days']} empty={m['empty_days']} missing={len(m['missing_days'])}",flush=True)
    if not m["complete"]:
        print(f"::warning title=Partial historical archive::{year}: {len(m['missing_days'])} dates remain unavailable after bounded retries. All successful records persisted. See manifest.json.",flush=True)
        # Do not represent partial coverage as complete or waste a retry on
        # already successful dates. Exit nonzero only after all bounded passes.
        raise RuntimeError("historical coverage incomplete after retries; resume missing dates only")
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("market","news"))
    p.add_argument("year",type=int,choices=(2020,2021,2022,2023,2024,2025))
    a=p.parse_args(); root=DATA/"history"/a.kind/str(a.year); root.mkdir(parents=True,exist_ok=True)
    (acquire_market if a.kind=="market" else acquire_news)(a.year,root)
if __name__=="__main__": main()
