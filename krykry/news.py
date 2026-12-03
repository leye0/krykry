"""Optional historical headline signal; provider schema/coverage is audited."""
import json, urllib.parse, time
from datetime import datetime, timezone
from collections import defaultdict
from .market import get
from .settings import DATA, START, END, days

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

def main():
    DATA.mkdir(exist_ok=True)
    scores=defaultdict(list); seen=set(); success=0; failures=[]; truncated=[]; article_count=0; covered=set(); sample=[]; with_first_seen=0
    for d in days(START,END):
        try:
            obj=json.loads(get("https://cryptocurrency.cv/api/archive?"+urllib.parse.urlencode({"date":d,"start_date":d,"end_date":d,"limit":100})))
            items=obj.get("articles",obj.get("data",[]))
            if isinstance(items,dict): items=items.get("articles",[])
            if not isinstance(items,list): raise ValueError("unknown schema")
            success+=1
            if len(items)>=100: truncated.append(d)
            for a in items:
                if not isinstance(a,dict): continue
                ident=a.get("id") or a.get("url") or a.get("link") or a.get("title")
                if not ident or str(ident) in seen: continue
                seen.add(str(ident)); article_count+=1
                if a.get("first_seen"): with_first_seen+=1
                for dd,s,v in normalize(a):
                    if d<=dd<=END.isoformat() and utc_day(a.get("pub_date") or a.get("publishedAt") or a.get("pubDate") or a.get("published_at") or a.get("date"))==d:
                        scores[(dd,s)].append(v); covered.add(dd)
                        if len(sample)<12 and a.get("title"):
                            sample.append({"date":dd,"ticker":s[:-4],"title":str(a["title"])[:500]})
        except Exception as e:
            failures.append({"date":d,"type":type(e).__name__})
            if success==0 and len(failures)>=5: break
        time.sleep(1.1)
    result={}
    for (d,s),vs in scores.items(): result.setdefault(d,{})[s]=sum(vs)/len(vs)
    meta={"successful_days":success,"scored_days":len(covered),"articles":article_count,"failures":failures,
          "possibly_truncated_days":truncated,"source":"cryptocurrency.cv archive, provider labels","articles_with_first_seen":with_first_seen,"first_seen_verified":False}
    (DATA/"headline-sample.json").write_text(json.dumps(sample))
    (DATA/"news.json").write_text(json.dumps(result))
    (DATA/"news-meta.json").write_text(json.dumps(meta,indent=2))
    print("News days with score:",len(covered))
if __name__=="__main__": main()
