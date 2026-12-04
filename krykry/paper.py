"""Public GET only, persistent CAD paper portfolios."""
import json,math,sys,time,urllib.request,urllib.parse
from datetime import datetime,timezone,date,timedelta
from pathlib import Path
from decimal import Decimal,ROUND_DOWN
import numpy as np
from .settings import STABLE,DATA,days
from .formulas import roll,lag
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising
from .defensive import EVENTS
from .storage import atomic_json
from . import ndax_public as ndax
FEE=ndax.FEE
VENUE=ndax.VENUE
INITIAL=1000.
STATE=Path("site/paper.json")
CANDLES=Path("site/paper-candles.json")
REQUEST=Path("paper/agent-request.json")
BTC="BTC"
def now():return datetime.now(timezone.utc)
def get(host,path,params=None):
    allowed={"https://api.kraken.com/0/public/":{"AssetPairs","Depth"},"https://data-api.binance.vision/api/v3/":{"exchangeInfo","klines"}}
    if path not in allowed.get(host,()):raise ValueError("public endpoints only")
    url=host+path+("?"+urllib.parse.urlencode(params) if params else "")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"KryKry-paper/1.0"}),timeout=25) as r:a=json.load(r)
    if isinstance(a,dict) and (a.get("error") or a.get("code")):raise RuntimeError(str(a)[:500])
    return a.get("result",a) if isinstance(a,dict) else a
def kraken(path,params):return get("https://api.kraken.com/0/public/",path,params)
def binance(path,params=None):return get("https://data-api.binance.vision/api/v3/",path,params)
def markets():
    out={}
    for k,a in kraken("AssetPairs",{"country_code":"CA","aclass_base":"currency"}).items():
        w=a.get("wsname","").split("/")
        if len(w)!=2 or w[1]!="CAD" or a.get("status")!="online":continue
        s="BTC" if w[0]=="XBT" else w[0]
        if s in STABLE or s in ("USD","EUR","GBP","AUD","CHF","JPY","XAUT","PAXG") or not s.isalnum():continue
        out[s]={"pair":k,"name":a["altname"],"decimals":int(a["lot_decimals"]),"min_qty":float(a["ordermin"]),"min_cost":float(a.get("costmin",1))}
    if BTC not in out:raise RuntimeError("Canada BTC/CAD unavailable")
    return out
def update_candles(cache,pairs,day):
    end=day-timedelta(days=1);lo=day-timedelta(days=400)
    tradable={x["baseAsset"] for x in binance("exchangeInfo")["symbols"] if x.get("quoteAsset")=="USDT" and x.get("status")=="TRADING"}
    symbols=sorted(set(pairs)&tradable)
    if BTC not in symbols:raise RuntimeError("BTC signal unavailable")
    result={s:{k:v for k,v in bars.items() if str(lo)<=k<=str(end)} for s,bars in cache.items()}
    for s in symbols:
        b=result.setdefault(s+"USDT",{})
        start=max(lo,date.fromisoformat(max(b))+timedelta(days=1)) if b else lo
        if start<=end:
            rows=binance("klines",{"symbol":s+"USDT","interval":"1d","startTime":int(datetime.combine(start,datetime.min.time(),timezone.utc).timestamp()*1000),"endTime":int(datetime.combine(day,datetime.min.time(),timezone.utc).timestamp()*1000)-1,"limit":1000})
            for x in rows:
                k=datetime.fromtimestamp(x[0]/1000,timezone.utc).date().isoformat()
                if str(start)<=k<=str(end):
                    v=[float(x[1]),float(x[4]),float(x[7])]
                    if not all(math.isfinite(z) for z in v) or min(v[:2])<=0 or v[2]<0:raise ValueError("bad candle")
                    if k in b:raise ValueError("duplicate closed candle")
                    b[k]=v
            time.sleep(.15)
    if str(end) not in result["BTCUSDT"]:raise RuntimeError("missing latest BTC closed bar")
    return result
def signals(cache,day,pairs):
    names=sorted(s for s in cache if s[:-4] in pairs);dates=list(days(day-timedelta(days=400),day));di={d:i for i,d in enumerate(dates)}
    c=np.full((len(dates),len(names)),np.nan);v=c.copy()
    for j,s in enumerate(names):
        for k,b in cache[s].items():
            if k in di:c[di[k],j]=b[1];v[di[k],j]=b[2]
    btc=names.index("BTCUSDT")
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(c);r=lc-lag(lc,1)
        e=np.isfinite(lag(roll(r,30),1))&(lag(roll(v,30),1)>=1e6)
    e[:,btc]=False
    for j,s in enumerate(names):
        if s in EVENTS:e[:,j]&=np.array([d<EVENTS[s] for d in dates])
    x=features(c,v,e)
    active=e&(x["a3"]<=np.log(.95))&(x["shock"]<=-2)
    event=rising(active)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    gate=bool(gates(c[:,btc:btc+1])["asym5_2"][-1,0])
    universe={s[:-4]:{"close_usdt":float(c[-2,j]),"return3":float(np.expm1(x["a3"][-1,j])),"shock":float(x["shock"][-1,j]),"liquidity_usdt":float(x["liquidity"][-1,j])} for j,s in enumerate(names) if all(np.isfinite(z) for z in (c[-2,j],x["shock"][-1,j],x["a3"][-1,j],x["liquidity"][-1,j]))}
    candidates=sorted([names[j][:-4] for j in np.flatnonzero(event[-1])],key=lambda s:(universe[s]["shock"],s))
    return {"day":str(day),"btc_gate":gate,"candidates":candidates,"universe":universe}
def wallet():return {"cash":INITIAL,"positions":{},"trades":[],"history":[],"last_day":None,"fees":0.}
def state():return {"schema":1,"venue":VENUE,"fee_rate":FEE,"mode":"PAPER_ONLY","currency":"CAD","initial":INITIAL,"reference":wallet(),"agent":wallet(),"snapshot":None,"decisions":[]}
def book(pair):
    a=kraken("Depth",{"pair":pair["name"],"count":50})
    if len(a)!=1:raise ValueError("unexpected depth response")
    b=next(iter(a.values()));o={k:[[float(x[0]),float(x[1])] for x in b[k]] for k in ("asks","bids")}
    if any(not o[k] or any(p<=0 or q<=0 or not math.isfinite(p+q) for p,q in o[k]) for k in o):raise ValueError("invalid book")
    o["asks"].sort();o["bids"].sort(reverse=True)
    if o["bids"][0][0]>=o["asks"][0][0]:raise ValueError("crossed book")
    o["observed_at"]=now().isoformat()
    return o
def sweep(levels,qty=None,budget=None):
    if (qty is None)==(budget is None):raise ValueError("choose qty or budget")
    filled=cost=0.
    for p,q in levels:
        take=min(q,max(0.,qty-filled) if qty is not None else max(0.,budget-cost)/p)
        filled+=take;cost+=take*p
    return filled,cost
def rounded(x,n):return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_DOWN))
def fill(w,s,side,amount,pair,b,day,reason,due=None,topup=False):
    if side=="buy":
        prev=w["positions"].get(s)
        if prev and not topup or not prev and len(w["positions"])>=11:return False
        budget=min(w["cash"],amount)/(1+FEE)
        q,c=sweep(b["asks"],budget=budget)
        if c<budget-1e-6:return False
        q=ndax.floor_step(q,pair["step"]) if "step" in pair else rounded(q,pair["decimals"]);q2,c=sweep(b["asks"],qty=q)
        if q2+1e-10<q or q<pair["min_qty"] or c<pair["min_cost"]:return False
        fee=c*FEE
        if c+fee>w["cash"]+1e-8:return False
        w["cash"]-=c+fee
        w["positions"][s]={"qty":float(Decimal(str(q))+Decimal(str(prev["qty"]))) if prev else q,"basis":c+fee+(prev["basis"] if prev else 0.),"entered":prev["entered"] if prev else day,"due":due,"mark":None}
        pnl=None
    elif side=="sell":
        if s not in w["positions"]:return False
        pos=w["positions"][s];q=pos["qty"]
        if "step" in pair and abs(ndax.floor_step(q+1e-12,pair["step"])-q)>1e-10:return False
        q2,c=sweep(b["bids"],qty=q)
        if q2+1e-10<q or q<pair["min_qty"] or c<pair["min_cost"]:return False
        fee=c*FEE;w["cash"]+=c-fee;pnl=c-fee-pos["basis"];del w["positions"][s]
    else:raise ValueError("side")
    w["fees"]+=fee
    w["trades"].append({"day":day,"venue":pair.get("venue",VENUE),"fee_rate":FEE,"timestamp":b["observed_at"],"symbol":s,"side":side,"quantity":q,"vwap":c/q,"notional_cad":c,"fee_cad":fee,"pnl_cad":pnl,"reason":reason,"book":b})
    assert w["cash"]>=-1e-8
    return True
def mark(w,books):
    missing=[]
    for s,p in w["positions"].items():
        if s not in books:missing.append(s);continue
        q,c=sweep(books[s]["bids"],qty=p["qty"])
        if q+1e-10<p["qty"]:missing.append(s);continue
        p["mark"]=c*(1-FEE)
    return w["cash"]+sum(p["mark"] if p["mark"] is not None else 0. for p in w["positions"].values()),missing
def record(w,books,day):
    v,missing=mark(w,books);w["last_day"]=day
    w["history"].append({"day":day,"timestamp":now().isoformat(),"equity_cad":v,"cash":w["cash"],"stale":missing,"fees":w["fees"]})
def reference(w,snap,pairs,books,day):
    if w["last_day"]==day:return
    held=set(w["positions"])
    for s in sorted(held):
        p=w["positions"][s]
        if (s==BTC and not snap["btc_gate"]) or (s!=BTC and p["due"]<=day):
            if s in books and s in pairs:fill(w,s,"sell",0,pairs[s],books[s],day,"EMA exit" if s==BTC else "three-day expiry")
    value,missing=mark(w,books)
    if not missing:
        if snap["btc_gate"] and BTC in books:fill(w,BTC,"buy",w["cash"],pairs[BTC],books[BTC],day,"EMA65 entry/refill",topup=True)
        elif not snap["btc_gate"]:
            for s in snap["candidates"]:
                if s in held or s in w["positions"] or s not in books or sum(k!=BTC for k in w["positions"])>=10:continue
                fill(w,s,"buy",.1*value,pairs[s],books[s],day,"original severe liquid shock",str(date.fromisoformat(day)+timedelta(days=3)))
    record(w,books,day)
def agent(w,req,snap,pairs,books,day):
    if w["last_day"]==day:raise ValueError("agent already processed this UTC day")
    if req.get("day")!=day or snap["day"]!=day or req.get("mode")!="PAPER_ONLY":raise ValueError("stale or non-paper request")
    orders=req.get("orders");why=req.get("reason")
    if not isinstance(orders,list) or len(orders)>20 or not isinstance(why,str) or not 1<=len(why)<=4000:raise ValueError("invalid request")
    seen=set()
    for o in orders:
        s=o.get("symbol");side=o.get("side")
        if s in seen or s not in pairs or side not in ("buy","sell"):raise ValueError("invalid/duplicate order")
        seen.add(s)
        if side=="buy":
            a=o.get("cad")
            if s not in snap["universe"] or not isinstance(a,(int,float)) or isinstance(a,bool) or not math.isfinite(a) or a<=0 or a>INITIAL*100:raise ValueError("invalid buy")
        elif s not in w["positions"]:raise ValueError("no position to sell")
    outcomes=[]
    for o in sorted(orders,key=lambda o:o["side"]!="sell"):
        s=o["symbol"];side=o["side"]
        ok=bool(s in books and fill(w,s,side,o.get("cad",0),pairs[s],books[s],day,why,topup=True))
        outcomes.append({"order":o,"filled":ok})
    record(w,books,day)
    return outcomes
def migrate(st):
    if st.get("venue")==VENUE:return st
    if st.get("venue","kraken_cad")!="kraken_cad":raise ValueError("unexpected previous venue")
    # No fictitious transfer, forced sale or reset of invested capital.
    for k in ("reference","agent"):
        w=st[k]
        if w["positions"] or w["trades"] or abs(w["cash"]-INITIAL)>1e-8 or w["fees"]!=0:
            raise ValueError("cannot migrate a non-pristine wallet without explicit accounting")
    new=state()
    new["previous_venues"]=[{"venue":"kraken_cad","archived_at":now().isoformat(),"state":st}]
    new["migration"]={"from":"kraken_cad","to":VENUE,"timestamp":now().isoformat(),"reason":"both original wallets remained in cash"}
    return new
def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "snapshot"
    day=now().date();d=str(day)
    st=json.loads(STATE.read_text()) if STATE.exists() else state()
    assert st["mode"]=="PAPER_ONLY" and st["schema"]==1
    if mode=="agent" and st.get("venue")!=VENUE:raise ValueError("NDAX snapshot not initialized")
    st=migrate(st)
    pairs=ndax.markets()
    if mode=="snapshot":
        if st["reference"]["last_day"]==d:print("PAPER snapshot already recorded",d);return
        cache=json.loads(CANDLES.read_text()) if CANDLES.exists() else json.loads((DATA/"market.json").read_text())
        cache=update_candles(cache,pairs,day);atomic_json(CANDLES,cache)
        snap=signals(cache,day,pairs);snap["venue"]=VENUE;snap["fee_rate"]=FEE;st["snapshot"]=snap
        targets=set(snap["candidates"])|{BTC,"ETH","SOL"}|set(st["reference"]["positions"])|set(st["agent"]["positions"])
    elif mode=="agent":
        req=json.loads(REQUEST.read_text());snap=st["snapshot"]
        if not snap or snap["day"]!=d or req.get("day")!=d:raise ValueError("no same-day snapshot or request")
        if st["agent"]["last_day"]==d:print("PAPER agent already recorded",d);return
        targets=set(st["agent"]["positions"])|{o["symbol"] for o in req["orders"]}
    else:raise ValueError("mode")
    books={};errors={}
    for s in sorted(targets):
        if s not in pairs:errors[s]="not on Canadian CAD market";continue
        try:books[s]=ndax.book(pairs[s])
        except Exception as exc:errors[s]=str(exc)[:300]
        time.sleep(.15)
    if mode=="snapshot":
        if BTC not in books:raise RuntimeError("NDAX BTC book unavailable: "+str(errors))
        # Validate both directions against the live book in an ephemeral wallet only.
        demo=wallet()
        if not fill(demo,BTC,"buy",100.,pairs[BTC],books[BTC],d,"nonpersisted live execution probe"):raise RuntimeError("NDAX buy probe failed")
        if not fill(demo,BTC,"sell",0.,pairs[BTC],books[BTC],d,"nonpersisted live execution probe"):raise RuntimeError("NDAX sell probe failed")
        snap["execution_probe"]={"budget_cad":100.,"buy":{k:v for k,v in demo["trades"][0].items() if k!="book"},"sell":{k:v for k,v in demo["trades"][1].items() if k!="book"},"roundtrip_cost_cad":1000.-demo["cash"],"persisted_to_wallet":False}
        reference(st["reference"],snap,pairs,books,d)
        snap["markets"]=pairs;snap["quotes"]={s:{"bid":b["bids"][0][0],"ask":b["asks"][0][0],"observed_at":b["observed_at"]} for s,b in books.items()}
        snap["errors"]=errors;snap["captured_at"]=now().isoformat()
    else:
        outcomes=agent(st["agent"],req,snap,pairs,books,d)
        st["decisions"].append({"day":d,"timestamp":now().isoformat(),"request":req,"outcomes":outcomes,"errors":errors})
    atomic_json(STATE,st)
    print("PAPER VENUE",VENUE,"markets",len(pairs),"universe",len(st["snapshot"]["universe"]),"gate",st["snapshot"]["btc_gate"],"candidates",st["snapshot"]["candidates"],"probe",json.dumps(st["snapshot"].get("execution_probe")),"errors",json.dumps(errors),flush=True)
    print("PAPER",mode,d,json.dumps({k:{"cash":st[k]["cash"],"positions":list(st[k]["positions"]),"trades":len(st[k]["trades"]),"last_day":st[k]["last_day"]} for k in ("reference","agent")}),flush=True)
if __name__=="__main__":main()
