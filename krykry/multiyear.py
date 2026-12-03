"""Frozen, offline multi-year benchmark. No source requests or parameter fitting."""
import json, math, statistics
from collections import Counter, defaultdict
from datetime import date,timedelta
from .settings import DATA,SITE,START,WARMUP,days
from .storage import atomic_json,digest
from .news import publication,normalize
from . import backtest,risk

FIRST=date(2023,1,1)
TRADE_START=FIRST+timedelta(days=32)
YEARS=(2023,2024,2025)

def read(p): return json.loads(p.read_text())

def merge_market(data):
    result={}; sources=[]
    def add(shard):
        for symbol,bars in shard.items():
            dest=result.setdefault(symbol,{})
            for day,bar in bars.items():
                if day in dest:
                    if dest[day]!=bar: raise ValueError("conflicting bar "+symbol+" "+day)
                    raise ValueError("overlapping shard "+symbol+" "+day)
                if len(bar)!=3 or not all(math.isfinite(x) for x in bar) or min(bar[:2])<=0 or bar[2]<0:
                    raise ValueError("invalid price record")
                dest[day]=bar
    for y in YEARS:
        root=data/"history"/"market"/str(y); m=read(root/"manifest.json"); s=read(root/"market.json")
        expected_end=min(date(y,12,31),WARMUP-timedelta(days=1))
        if not m["complete"] or m["start"]!=str(date(y,1,1)) or m["end"]!=str(expected_end) or digest(s)!=m["sha256"]:
            raise ValueError("invalid market shard "+str(y))
        if any(not m["start"]<=d<=m["end"] for bars in s.values() for d in bars): raise ValueError("bar outside shard")
        add(s); sources.append({"year":y,"bars":m["bars"],"sha256":m["sha256"]})
    m=read(data/"market-meta.json"); s=read(data/"market.json"); end=date.fromisoformat(m["actual_end"])
    if m["start"]!=str(START) or end<date(2026,12,2): raise ValueError("invalid original snapshot")
    if any(d<str(WARMUP) for bars in s.values() for d in bars): raise ValueError("original snapshot outside range")
    if sum(map(len,s.values()))!=m["bars"]: raise ValueError("original bar count mismatch")
    add(s); sources.append({"year":"original","bars":m["bars"],"sha256":digest(s)})
    counts=Counter(d for bars in result.values() for d in bars)
    missing=[d for d in days(FIRST,end) if counts[d]<100 or d not in result.get("BTCUSDT",{})]
    if missing: raise ValueError("market continuity gap: "+str(missing[:20]))
    meta={"start":str(FIRST),"trade_start":str(TRADE_START),"actual_end":str(end),"bars":sum(counts.values()),
          "pairs":len(result),"days":len(list(days(FIRST,end))),"daily_coverage":dict(sorted(counts.items())),"sources":sources}
    return result,meta

def merge_news(data,end):
    items_by_day={}; sources=[]
    for y in YEARS:
        root=data/"history"/"news"/str(y); m=read(root/"manifest.json")
        expected_end=min(date(y,12,31),START-timedelta(days=1))
        if not m["complete"] or m["start"]!=str(date(y,1,1)) or m["end"]!=str(expected_end): raise ValueError("incomplete news "+str(y))
        hashes={}
        for d in days(date(y,1,1),expected_end):
            rec=read(root/"days"/(d+".json"))
            if rec["date"]!=d or rec["schema"]!=1: raise ValueError("invalid news record")
            items_by_day[d]=rec["items"]; hashes[d]=digest(rec["items"])
        if digest(hashes)!=m["sha256"]: raise ValueError("news shard hash mismatch "+str(y))
        sources.append({"year":y,"days":len(hashes),"sha256":m["sha256"]})
    hashes={}
    original=read(data/"news-meta.json")
    # Original contains one extra day after the last market bar.
    for d in days(START,date(2026,12,3)):
        rec=read(data/"news-days"/(d+".json"))
        if rec["date"]!=d or rec["schema"]!=1 or d in items_by_day: raise ValueError("invalid original news record")
        items_by_day[d]=rec["items"]; hashes[d]=digest(rec["items"])
    if digest(hashes)!=original["snapshot_sha256"]: raise ValueError("original news hash mismatch")
    sources.append({"year":"original","days":len(hashes),"sha256":digest(hashes)})
    scores=defaultdict(list); seen=set(); articles=0; first_seen=0; truncated=[]; coverage=defaultdict(lambda:{"articles":0,"saved_days":0,"scored_days":0,"truncated_days":0})
    for d in days(FIRST,end):
        items=items_by_day[d]; y=d[:4]; coverage[y]["saved_days"]+=1
        if len(items)>=100: truncated.append(d); coverage[y]["truncated_days"]+=1
        for a in items:
            if publication(a)!=d: continue
            ident=a.get("id") or a.get("url") or a.get("link") or a.get("title")
            if not ident or str(ident) in seen: continue
            seen.add(str(ident)); articles+=1; coverage[y]["articles"]+=1
            if a.get("first_seen") or a.get("firstSeen") or a.get("captured_at"): first_seen+=1
            for dd,s,v in normalize(a):
                if d<=dd<=str(end): scores[(dd,s)].append(v)
    result={}
    for (d,s),vs in scores.items(): result.setdefault(d,{})[s]=sum(vs)/len(vs)
    for d in result: coverage[d[:4]]["scored_days"]+=1
    meta={"saved_days":sum(x["saved_days"] for x in coverage.values()),"unique_articles":articles,
          "scored_days":len(result),"articles_with_first_seen":first_seen,"first_seen_verified":False,
          "possibly_truncated_days":len(truncated),"by_year":dict(coverage),"sources":sources}
    return result,meta

def summary(r,start,end,keep_curve=False):
    out={k:v for k,v in r.items() if k not in ("curve","transactions","holdings")}
    out["start"]=str(start); out["end"]=str(end)
    out["cagr_pct"]=100*((r["final"]/1000)**(365.25/(end-start).days)-1)
    if keep_curve: out["curve"]=r["curve"]
    return out

def segments(end):
    return [(max(TRADE_START,date(y,1,1)),min(end,date(y+1,1,1))) for y in range(2023,2027)]

def main():
    market,meta=merge_market(DATA); end=date.fromisoformat(meta["actual_end"])
    news,nmeta=merge_news(DATA,end)
    print("MERGED",meta["bars"],meta["pairs"],meta["days"],"NEWS",nmeta["unique_articles"],nmeta["saved_days"],nmeta["scored_days"],flush=True)
    atomic_json(DATA/"merged-market.json",market); atomic_json(DATA/"merged-market-meta.json",meta)
    atomic_json(DATA/"merged-news.json",news); atomic_json(DATA/"merged-news-meta.json",nmeta)
    cache={d:backtest.features(market,date.fromisoformat(d),news) for d in days(TRADE_START-timedelta(days=1),end)}
    modes=backtest.STRATEGIES+list(risk.MODES)
    def run(mode,a,b,fee=.004,lag=0):
        if mode.startswith("C"):
            return risk.simulate(market,cache,mode,a,b,fee=fee,lag=lag)
        return backtest.simulate(market,news,mode,a,b,fee=fee,signal_lag=lag,feature_cache=cache)
    rows=[]
    for mode in modes:
        for fee in (.002,.004,.008):
            r=run(mode,TRADE_START,end,fee)
            rows.append(summary(r,TRADE_START,end,fee==.004))
            print("MULTI",mode,fee,round(r["final"],2),round(r["drawdown_pct"],2),flush=True)
    yearly=[]; delayed=[]
    for mode in modes:
        for a,b in segments(end):
            r=run(mode,a,b); y=summary(r,a,b); y["year"]=a.year; yearly.append(y)
            print("YEAR",a.year,mode,round(r["final"],2),flush=True)
        r=run(mode,TRADE_START,end,lag=1); delayed.append(summary(r,TRADE_START,end))
    SITE.mkdir(exist_ok=True)
    atomic_json(SITE/"multiyear.json",{"version":"0.4","capital":1000,"currency":"USDT","market":meta,"news":nmeta,
        "results":rows,"yearly_reset":yearly,"delayed":delayed,
        "methodology":"All 26 rules frozen before observing 2023–2025 results; 2026 previously studied. Retrospective evaluation only, no parameter search. Yearly runs reset to 1000 USDT; continuous portfolio results are separate. Prior UTC close signals and next open fills; cost 0.10% slippage each side."})
if __name__=="__main__": main()
