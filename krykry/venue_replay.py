"""One-time controlled venue replay; historical fills are proxies, never observed L2."""
import copy,json,math,time,urllib.request
from datetime import date,datetime,timezone,timedelta
from pathlib import Path
from . import venue_compare as v,paper,ndax_public as ndax,paper_replay as pr
from .storage import atomic_json
START=pr.START
CUTOVER=pr.CUTOVER
INPUT=Path("site/venue-replay-inputs.json")
SLIP=.005

def ms(d):
    return int(datetime.combine(d,datetime.min.time(),timezone.utc).timestamp()*1000)

def fx_history():
    url="https://www.bankofcanada.ca/valet/observations/FXUSDCAD/json?start_date=2026-08-25&end_date=2026-12-04"
    with urllib.request.urlopen(url,timeout=30) as r: rows=json.load(r)["observations"]
    return {x["d"]:v.positive(x["FXUSDCAD"]["v"]) for x in rows if x.get("FXUSDCAD",{}).get("v")}

def fx_before(rows,d):
    key=max(k for k in rows if k<str(d))
    if (d-date.fromisoformat(key)).days>7:raise ValueError("stale historical FX")
    return {"cad_per_usdc_proxy":rows[key],"date":key}

def funding(s,start,end):
    rows=[];cursor=start
    # API caps time-range results; request <= 10 days per call.
    while cursor<=end:
        stop=min(end,cursor+240*v.HOUR-1)
        batch=v.info("fundingHistory",coin=s,startTime=cursor,endTime=stop)
        if not isinstance(batch,list):raise ValueError("invalid funding response")
        rows.extend(x for x in batch if cursor<=int(x["time"])<=stop)
        cursor=stop+1
        time.sleep(.3)
    result={}
    for x in rows:
        raw=int(x["time"]);t=round(raw/v.HOUR)*v.HOUR
        if abs(raw-t)>60000 or t in result:raise ValueError("invalid/duplicate funding timestamp")
        rate=float(x["fundingRate"])
        if not math.isfinite(rate):raise ValueError("invalid funding")
        result[t]=rate
    return [{"time":t,"fundingRate":rate} for t,rate in sorted(result.items())]

def collect(cache,np,hp,old):
    common=set(np)&set(hp)&{s[:-4] for s in cache if s.endswith("USDT")}
    snaps=pr.plan(cache,common)
    needed={"BTC"}|{s for x in snaps.values() if not x["btc_gate"] for s in x["candidates"]}
    hist=json.loads(pr.HISTORY.read_text())
    data=json.loads(INPUT.read_text()) if INPUT.exists() else {"schema":1,"start":str(START),"cutover":str(CUTOVER),"common":sorted(common),"ndax":{},"hyperliquid":{},"fx":fx_history()}
    if data["start"]!=str(START) or data["cutover"]!=str(CUTOVER) or set(data["common"])!=common:raise ValueError("replay universe changed")
    print("REPLAY UNIVERSE",len(common),"needed",sorted(needed),flush=True)
    for s in sorted(needed):
        i=np[s]["instrument_id"]
        if s not in data["ndax"]:
            a=hist["assets"].get(s)
            if a and a["instrument_id"]==i:data["ndax"][s]=a["bars"]
            else:
                raw=ndax.get("GetTickerHistory",{"OMSId":1,"InstrumentId":i,"Interval":86400,"FromDate":"2026-09-03 00:00:00","ToDate":"2026-12-04 00:00:00"})
                data["ndax"][s]=pr.parse(raw,i)
        if s not in data["hyperliquid"]:
            start=ms(START-timedelta(days=1));end=ms(CUTOVER)
            bars=v.info("candleSnapshot",req={"coin":s,"interval":"1h","startTime":start,"endTime":end})
            if not isinstance(bars,list) or not bars:raise ValueError("missing Hyperliquid bars "+s)
            by={}
            for b in bars:
                t=int(b["t"])
                if t%v.HOUR or t in by or b.get("s",s)!=s:raise ValueError("invalid hourly candle")
                op,lo,hi,cl=(v.positive(b[k]) for k in ("o","l","h","c"))
                vol=float(b["v"])
                if not lo<=min(op,cl)<=max(op,cl)<=hi or not math.isfinite(vol) or vol<0:raise ValueError("invalid OHLCV")
                by[t]=b
            rates=funding(s,ms(START),end+60000)
            data["hyperliquid"][s]={"bars":list(by.values()),"funding":rates}
        atomic_json(INPUT,data)
        print("REPLAY INPUT",s,len(data["ndax"][s]),len(data["hyperliquid"][s]["bars"]),len(data["hyperliquid"][s]["funding"]),flush=True)
    return data,snaps

def proxy(bars,d,s):
    t=ms(d);b=bars.get(t)
    prior=[bars.get(t-k*v.HOUR) for k in range(1,25)]
    if b is None or any(x is None for x in prior):return None
    p=v.positive(b["o"]);q=.01*sum(float(x["v"]) for x in prior)
    if q<=0:return None
    return {"asks":[[p*(1+SLIP),q]],"bids":[[p*(1-SLIP),q]],"observed_ms":t,
            "historical":True,"source":"hyperliquid hourly open proxy","slippage_per_side":SLIP}

def simulate(data,snaps,np,hp):
    rate=fx_before(data["fx"],START)["cad_per_usdc_proxy"]
    ws={"ndax_1x":paper.wallet(),"hyperliquid_1x":v.wallet(1000/rate),"hyperliquid_2x":v.wallet(1000/rate)}
    bars={s:{int(b["t"]):b for b in a["bars"]} for s,a in data["hyperliquid"].items()}
    gaps=[]
    for day,snap in snaps.items():
        d=date.fromisoformat(day);t=ms(d);rate=fx_before(data["fx"],d)
        targets={"BTC"}|set(snap["candidates"])|set().union(*(set(w["positions"]) for w in ws.values()))
        nb={};hb={}
        for s in sorted(targets):
            a=data["ndax"].get(s,{})
            b=pr.proxy(a.get(day),a.get(str(d-timedelta(days=1))),day,s,np[s]["instrument_id"])
            c=proxy(bars.get(s,{}),d,s)
            # For an unavailable new entry, exclude from ALL portfolios.
            if b and c:nb[s]=b;hb[s]=c
            else:gaps.append({"day":day,"symbol":s,"ndax":bool(b),"hyperliquid":bool(c)})
        if "BTC" not in nb or any(s not in nb for w in ws.values() for s in w["positions"]):raise ValueError("missing BTC or held asset "+day)
        snap=dict(snap,candidates=[s for s in snap["candidates"] if s in nb])
        w=ws["ndax_1x"];n=len(w["trades"])
        paper.reference(w,snap,np,nb,day)
        for x in w["trades"][n:]:x["phase"]="retrospective"
        w["history"][-1].update(phase="retrospective",timestamp=day+"T00:00:00Z")
        for lev,key in enumerate(v.NAMES[1:],1):
            w=ws[key];n=len(w["trades"])
            for s,p in list(w["positions"].items()):
                start=p["checked_ms"]
                raw=data["hyperliquid"][s]
                rows=[x for x in raw["funding"] if start<int(x["time"])<=t]
                candles=[b for k,b in bars[s].items() if start<=k<=t]
                v.carry(w,s,dict(hp[s],mark=v.positive(bars[s][t]["o"])),rows,candles,t,day)
            v.reference(w,snap,hp,hb,lev,day)
            for x in w["trades"][n:]:x["phase"]="retrospective"
            eq=v.value(w,hb)
            w["history"].append({"day":day,"phase":"retrospective","equity_cad":eq*rate["cad_per_usdc_proxy"],"equity_usdc":eq,"cash_usdc":w["cash"],"fees_usdc":w["fees"],"funding_paid_usdc":w["funding_paid"],"liquidations":w["liquidations"],"fx":rate})
    return ws,gaps

def main():
    old=json.loads(v.STATE.read_text())
    if old.get("replay"):print("Replay already applied");return
    if old["last_day"]!=str(CUTOVER) or paper.now().date()!=CUTOVER:raise ValueError("cutover changed; refuse to erase later observed sessions")
    for w in old["wallets"].values():
        if w["trades"] or w["positions"] or w["fees"] or len(w["history"])!=1:raise ValueError("refuse to replace non-pristine prospective wallet")
    cache=json.loads(v.CACHE.read_text())
    np=ndax.markets();hp=v.catalog(v.info("metaAndAssetCtxs"))
    data,snaps=collect(cache,np,hp,old)
    ws,gaps=simulate(data,snaps,np,hp)
    n=copy.deepcopy(old)
    n.update(start_day=str(START),last_day=str(CUTOVER-timedelta(days=1)),wallets=ws,
        pre_replay=old,replay={"start":str(START),"end":str(CUTOVER-timedelta(days=1)),"live_from":str(CUTOVER),
        "computed_at":paper.now().isoformat(),"gaps":gaps,"historical_execution_allowance_per_side":SLIP,
        "historical_depth":"1% previous completed daily volume","catalog":"current common catalog projected backward",
        "fx":"previous published Bank of Canada USD/CAD observation; USDC parity assumed",
        "seed_equity_cad":{k:w["history"][-1]["equity_cad"] for k,w in ws.items()}})
    atomic_json(v.STATE,n)
    # Re-observe actual public order books for the new seeded balances.
    v.main()
    result=json.loads(v.STATE.read_text())
    if result["last_day"]!=str(CUTOVER):raise ValueError("cutover not recorded")
    print("REPLAY VERIFIED",json.dumps(result["replay"]),flush=True)
if __name__=="__main__":main()
