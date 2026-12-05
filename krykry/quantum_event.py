"""Retrospective post-quantum news replay. Public market data only, no trading."""
import csv,io,json,math,hashlib,time,urllib.parse,zipfile
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
from .market import get

M=60000
def ms(s):return int(datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()*1000)
def stamp(t):return datetime.fromtimestamp(t/1000,timezone.utc).isoformat()
START=ms("2026-11-27T00:00Z")
END=ms("2026-12-05T00:00Z")
EVENTS=[
 {"id":"papers","utc":"2026-11-30T23:01Z","precision":"reported minute","source":"https://financefeeds.com/why-is-bitcoin-dropping-quantum-sell-off/"},
 {"id":"nsa_public_by","utc":"2026-12-02T16:28Z","precision":"Reuters published 16:27:16; rounded up, not original release","source":"https://www.reuters.com/legal/litigation/us-says-ai-advances-do-not-pose-immediate-widespread-threat-encryption-2026-12-02/"},
 {"id":"joint_dissemination","utc":"2026-12-03T03:18Z","precision":"reported dissemination minute, not first publication","source":"https://aperiodic.io/replays/2026-12-03"},
 {"id":"btc_sell_report","utc":"2026-12-03T04:20Z","precision":"retrospective market marker, not a news signal","source":"https://aperiodic.io/replays/2026-12-03"}]
PANEL={"BTC":"benchmark","ETH":"control","SOL":"control","DOGE":"control","ALGO":"theme","CKB":"theme","STRK":"theme","NEAR":"theme","TAO":"theme","CELL":"theme","QRL":"theme","QANX":"theme","ABEL":"theme"}
def insert(rows,t,v):
    t=int(t);t=t//1000 if t>=10**14 else t
    if not START<=t<END or t%M:raise ValueError("timestamp outside requested grid")
    v=list(map(float,v))
    if len(v)!=6 or not all(math.isfinite(a) for a in v) or min(v[:4])<=0 or min(v[4:])<0 or v[1]<max(v[0],v[2],v[3]) or v[2]>min(v[0],v[3]):raise ValueError("invalid OHLCV")
    if t in rows and rows[t]!=v:raise ValueError("conflicting duplicate")
    rows[t]=v

def mexc(symbol):
    rows={};sources=[];errors=[]
    for a in range(START,END,500*M):
        b=min(a+500*M,END)
        url="https://api.mexc.com/api/v3/klines?"+urllib.parse.urlencode(dict(symbol=symbol+"USDT",interval="1m",startTime=a,endTime=b-1,limit=500))
        try:
            raw=get(url);data=json.loads(raw)
            if not isinstance(data,list):raise ValueError(str(data)[:200])
            chunk={}
            for r in data:
                if not a<=int(r[0])<b:raise ValueError("API ignored requested interval")
                insert(chunk,r[0],[*r[1:6],r[7]])
            rows.update(chunk)
            sources.append(dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),rows=len(chunk)))
        except Exception as e:
            errors.append(dict(url=url,error=str(e)))
            if not rows and len(errors)>=2:break
        time.sleep(.15)
    return rows,sources,errors

def binance(symbol):
    rows={};sources=[];errors=[]
    for a in range(START,END,1440*M):
        d=stamp(a)[:10];s=symbol+"USDT"
        url=f"https://data.binance.vision/data/spot/daily/klines/{s}/1m/{s}-1m-{d}.zip"
        try:
            raw=get(url,missing=True)
            if raw is None:raise ValueError("archive absent")
            checksum=get(url+".CHECKSUM").decode().split()[0].lower()
            sha=hashlib.sha256(raw).hexdigest()
            if sha!=checksum:raise ValueError("checksum mismatch")
            chunk={}
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                names=[n for n in z.namelist() if n.endswith(".csv")]
                if len(names)!=1:raise ValueError("unexpected archive")
                for r in csv.reader(io.StringIO(z.read(names[0]).decode("utf-8-sig"))):
                    if not r or not r[0].isdigit():continue
                    t=int(r[0]);t=t//1000 if t>=10**14 else t
                    if not a<=t<a+1440*M:raise ValueError("wrong day")
                    insert(chunk,t,[*r[1:6],r[7]])
            rows.update(chunk);sources.append(dict(url=url,sha256=sha,rows=len(chunk)))
        except Exception as e:errors.append(dict(url=url,error=str(e)))
    return rows,sources,errors

def pct(a,b):return 100*(a/b-1)
def study(rows,btc,t):
    # timestamps are candle opens; t-1m is the last closed candle at anchor.
    # minute marker is rounded up another minute for reaction tests.
    ref=rows.get(t-M);benchmark=btc.get(t-M)
    if ref is None or benchmark is None or ref[4]<=0 or benchmark[4]<=0:return {"status":"no traded anchor"}
    p=ref[3];q=benchmark[3]
    def obs(k):
        a=rows.get(t+(k-1)*M);b=btc.get(t+(k-1)*M)
        if a is None or b is None or a[4]<=0 or b[4]<=0:return None
        return dict(return_pct=pct(a[3],p),relative_btc_pct=pct(a[3]/b[3],p/q),quote_volume=a[5])
    horizons={str(k):obs(k) for k in (-360,-60,-15,1,5,15,30,60,120,240,480,720,1440)}
    out={}
    for field in ("return_pct","relative_btc_pct"):
        for threshold in (-5,-2,-1,1,2,5,10,20):
            first=None;confirm=None;streak=0
            for k in range(1,1441):
                o=obs(k);cross=o is not None and (o[field]>=threshold if threshold>0 else o[field]<=threshold)
                if cross:
                    if first is None:first=k
                    streak+=1
                    if streak==3:confirm=k;break
                else:streak=0
            out[f"{field}:{threshold}"]=dict(first_min=first,confirmed_min=confirm)
    # Delay from the news, then next observable OPEN; no fill in empty candles.
    replay=[]
    for delay in (1,5,15,30,60,120):
        entry=rows.get(t+delay*M)
        if entry is None or entry[4]<=0:continue
        for hold in (15,60,240):
            exit=rows.get(t+(delay+hold)*M)
            if exit is None or exit[4]<=0:continue
            gross=pct(exit[0],entry[0])
            replay.append(dict(delay_min=delay,hold_min=hold,gross_pct=gross,
                net_pct_by_roundtrip_bps={str(cost):gross-cost/100 for cost in (20,50,100,200)},
                entry_minute_quote=entry[5],exit_minute_quote=exit[5]))
    traded=[rows[t+i*M] for i in range(1440) if t+i*M in rows and rows[t+i*M][4]>0]
    return dict(status="ok",anchor_price=p,horizons=horizons,crossings=out,replay=replay,
      traded_minutes_24h=len(traded),quote_volume_24h=sum(v[5] for v in traded),
      peak_high_pct=max((pct(v[1],p) for v in traded),default=None))
def main():
    series={};meta={}
    for venue,fn,symbols in [("binance",binance,[s for s in PANEL if s not in ("CELL","QRL","QANX","ABEL")]),("mexc",mexc,list(PANEL))]:
        for s in symbols:
            rows,src,err=fn(s);key=venue+":"+s
            series[key]=rows;meta[key]=dict(rows=len(rows),traded=sum(v[4]>0 for v in rows.values()),sources=src,errors=err)
            print(key,len(rows),"errors",len(err),flush=True)
    reports={}
    for key,rows in series.items():
        venue,s=key.split(":");btc=series[venue+":BTC"]
        reports[key]={"group":PANEL[s],"events":{e["id"]:study(rows,btc,ms(e["utc"])+M) for e in EVENTS},
           "placebos":{d:study(rows,btc,ms(d+"T03:19Z")) for d in ("2026-11-27","2026-11-28","2026-11-29")}}
    Path("site").mkdir(exist_ok=True)
    def save(name,obj):Path("site",name).write_text(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")
    save("quantum-event-v1.json",dict(events=EVENTS,anchor_rule="reported minute plus one; last closed traded bar; no fill-forward",panel=PANEL,coverage=meta,results=reports,warning="Single retrospective event; post hoc panel; placebos descriptive; candle opens are fill proxies; no spreads/depth or causal proof. USDT quotes. No execution."))
    save("quantum-event-candles-v1.json",dict(columns=["open_time_ms","open","high","low","close","base_volume","quote_volume"],series={k:[[t,*v] for t,v in sorted(rows.items())] for k,rows in series.items()},coverage=meta))
    print("series with data",sum(bool(v) for v in series.values()),"of",len(series),flush=True)
if __name__=="__main__":main()
