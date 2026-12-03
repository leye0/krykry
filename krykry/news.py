"""Optional historical headline signal; provider schema/coverage is audited."""
import argparse, json, urllib.parse, time
from datetime import datetime, timezone
from collections import defaultdict
from .market import get
from .settings import DATA, START, END, days
from .storage import atomic_json, digest

def utc_day(v):
    if not v: return ""
    try:
        t=datetime.fromisoformat(str(v).replace("Z","+00:00"))
        return (t if t.tzinfo is None else t.astimezone(timezone.utc)).date().isoformat()
    except ValueError: return ""

def normalize(a):
    d=utc_day(a.get("pub_date") or a.get("publishedAt") or a.get("pubDate") or a.get("published_at") or a.get("date"))
    if not d: return []
    first=utc_day(a.get("first_seen") or a.get("firstSeen") or a.get("captured_at"))
    if first: d=max(d,first)
    tags=a.get("tickers") or a.get("currencies") or []
    if not isinstance(tags,list): return []
    sent=a.get("sentiment")
    if isinstance(sent,dict): sent=sent.get("label")
    score={"bullish":1,"positive":1,"bearish":-1,"negative":-1,"neutral":0}.get(str(sent).lower())
    if score is None: return []
    out=[]
    for tag in tags:
        s=tag if isinstance(tag,str) else tag.get("code",tag.get("symbol","")) if isinstance(tag,dict) else ""
        if s and s.isalnum(): out.append((d,s.upper()+"USDT",score))
    return out

# Keep only the fields needed for research; never cache or republish article bodies.
FIELDS=("id","url","link","title","pub_date","publishedAt","pubDate","published_at","date",
        "first_seen","firstSeen","captured_at","tickers","currencies","sentiment")
def publication(a):
    return utc_day(a.get("pub_date") or a.get("publishedAt") or a.get("pubDate") or a.get("published_at") or a.get("date"))

def fetch_day(d, root, allow_network=False, getter=get, sleeper=time.sleep):
    path=root/(d+".json")
    if path.exists():
        obj=json.loads(path.read_text())
        if obj.get("date")!=d or obj.get("schema")!=1 or not isinstance(obj.get("items"),list):
            raise ValueError("invalid saved news record: "+d)
        return obj["items"],False
    if not allow_network: return None,False
    raw=json.loads(getter("https://cryptocurrency.cv/api/archive?"+urllib.parse.urlencode({"date":d,"start_date":d,"end_date":d,"limit":100})))
    if not isinstance(raw,dict): raise ValueError("unknown archive schema")
    items=raw.get("articles",raw.get("data"))
    if isinstance(items,dict): items=items.get("articles")
    if not isinstance(items,list): raise ValueError("unknown archive schema")
    # Refuse to freeze an error page or a misdated nonempty response.
    if any(not isinstance(a,dict) for a in items): raise ValueError("invalid news item")
    if items and not any(publication(a)==d for a in items): raise ValueError("response contains no requested publication date")
    saved=[{k:a[k] for k in FIELDS if k in a} for a in items]
    atomic_json(path,{"schema":1,"date":d,"items":saved})
    sleeper(1.1)
    return saved,True

def build(data=DATA, allow_network=False):
    root=data/"news-days"; root.mkdir(parents=True,exist_ok=True)
    scores=defaultdict(list); seen=set(); failures=[]; truncated=[]; article_count=0; covered=set(); sample=[]; with_first_seen=0
    success=downloaded=reused=0; missing=[]; fingerprints={}
    for d in days(START,END):
        try:
            items,new=fetch_day(d,root,allow_network)
            if items is None:
                missing.append(d); continue
            downloaded+=new; reused+=not new
            fingerprints[d]=digest(items); success+=1
            if len(items)>=100: truncated.append(d)
            for a in items:
                if publication(a)!=d: continue
                ident=a.get("id") or a.get("url") or a.get("link") or a.get("title")
                if not ident or str(ident) in seen: continue
                seen.add(str(ident)); article_count+=1
                if a.get("first_seen") or a.get("firstSeen") or a.get("captured_at"): with_first_seen+=1
                for dd,s,v in normalize(a):
                    if d<=dd<=END.isoformat():
                        scores[(dd,s)].append(v); covered.add(dd)
                        if len(sample)<12 and a.get("title"):
                            sample.append({"date":dd,"ticker":s[:-4],"title":str(a["title"])[:500]})
        except Exception as e:
            failures.append({"date":d,"type":type(e).__name__})
            if allow_network: time.sleep(1.1)
            if allow_network and success==0 and len(failures)>=5: break
    result={}
    for (d,s),vs in scores.items(): result.setdefault(d,{})[s]=sum(vs)/len(vs)
    meta={"successful_days":success,"scored_days":len(covered),"articles":article_count,"failures":failures,
          "possibly_truncated_days":truncated,"source":"cryptocurrency.cv archive, provider labels",
          "articles_with_first_seen":with_first_seen,"first_seen_verified":False,
          "missing_days":missing,"downloaded_days":downloaded,"reused_days":reused,
          "snapshot_sha256":digest(fingerprints),"network_allowed":allow_network}
    atomic_json(data/"headline-sample.json",sample)
    atomic_json(data/"news.json",result)
    atomic_json(data/"news-meta.json",meta)
    print(f"News: downloaded={downloaded}, reused={reused}, missing={len(missing)}, failures={len(failures)}, scored={len(covered)}",flush=True)
    if success==0: raise RuntimeError("no saved news days; explicit acquisition required")
    return meta

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--acquire",action="store_true",help="Fetch only dates not already saved")
    args=p.parse_args()
    build(allow_network=args.acquire)
if __name__=="__main__": main()
