"""One-time retrospective seed, explicitly not observed LLM or historical fills."""
import copy,json,math,sys,time
from datetime import date,datetime,timezone,timedelta
from pathlib import Path
from . import paper,ndax_public as ndax
from .settings import days
from .storage import atomic_json
START=date(2026,9,4)
CUTOVER=date(2026,12,4)
HISTORY=Path("site/paper-history.json")
SLIP=.005
def parse(rows,i):
    if not isinstance(rows,list) or not rows:raise ValueError("empty NDAX candles")
    out={}
    for r in rows:
        # NDAX's extended response has candle start at index 9 and end at 0.
        # Refuse ambiguous or non-daily intervals instead of guessing alignment.
        if len(r)<10 or int(r[8])!=i:raise ValueError("unverified candle timestamp/instrument")
        a,b=int(r[9]),int(r[0])
        if a%86400000 or b-a!=86400000:raise ValueError("not a UTC daily interval")
        d=datetime.fromtimestamp(a/1000,timezone.utc).date().isoformat()
        op,hi,lo,cl,v=map(float,(r[3],r[1],r[2],r[4],r[5]))
        if not all(math.isfinite(x) for x in (op,hi,lo,cl,v)) or min(op,hi,lo,cl)<=0 or not lo<=min(op,cl)<=max(op,cl)<=hi or v<0:raise ValueError("invalid candle")
        if d in out:raise ValueError("duplicate candle")
        if date.fromisoformat(d)>=START-timedelta(days=1) and d<str(CUTOVER):
            out[d]={"open":op,"volume":v,"close":cl,"start_ms":a,"end_ms":b}
    return out
def plan(cache,pairs):
    return {d:paper.signals(cache,date.fromisoformat(d),pairs) for d in days(START,CUTOVER-timedelta(days=1))}
def collect():
    st=json.loads(paper.STATE.read_text());cache=json.loads(paper.CANDLES.read_text())
    if st.get("venue")!=paper.VENUE:raise ValueError("NDAX not initialized")
    if st.get("replay"):print("REPLAY already initialized");return
    pairs=st["snapshot"]["markets"];snaps=plan(cache,pairs)
    needed={"BTC"}|{s for snap in snaps.values() for s in snap["candidates"] if not snap["btc_gate"]}
    hist=json.loads(HISTORY.read_text()) if HISTORY.exists() else {"schema":1,"start":str(START),"end_exclusive":str(CUTOVER),"source":"NDAX GetTickerHistory 86400 UTC","assets":{}}
    if hist["start"]!=str(START) or hist["end_exclusive"]!=str(CUTOVER):raise ValueError("history range mismatch")
    for s in sorted(needed):
        pair=pairs[s];i=pair["instrument_id"]
        if s in hist["assets"]:
            if hist["assets"][s]["instrument_id"]!=i:raise ValueError("changed instrument ID")
            continue
        rows=ndax.get("GetTickerHistory",{"OMSId":1,"InstrumentId":i,"Interval":86400,"FromDate":"2026-09-03 00:00:00","ToDate":"2026-12-04 00:00:00"})
        bars=parse(rows,i)
        hist["assets"][s]={"instrument_id":i,"bars":bars,"raw":rows}
        atomic_json(HISTORY,hist)
        print("REPLAY CANDLES",s,len(bars),"first",min(bars,default=None),"last",max(bars,default=None),flush=True)
        time.sleep(1.05)
    if not HISTORY.exists():raise ValueError("missing historical store")
def proxy(bar,prior,d,s,i):
    if not bar or not prior or prior["volume"]<=0:return None
    # Opening print +/- fixed execution allowance; not actual historical L2.
    # Maximum simulated depth = 1% of previous completed daily base volume.
    p=bar["open"];q=.01*prior["volume"]
    return {"asks":[[p*(1+SLIP),q]],"bids":[[p*(1-SLIP),q]],"observed_at":d+"T00:00:00+00:00","venue":paper.VENUE,"instrument_id":i,"price_source":"historical_ndax_open_proxy","historical":True,"depth_assumption":"1% prior daily base volume","slippage_per_side":SLIP}
def replay(st,cache,hist):
    if st.get("replay"):return st
    for k in ("reference","agent"):
        w=st[k]
        if w["positions"] or w["trades"] or abs(w["cash"]-paper.INITIAL)>1e-8 or w["fees"]!=0:raise ValueError("refuse to overwrite existing trades")
    if paper.now().date()!=CUTOVER:raise ValueError("cutover date changed; do not fabricate intervening live sessions")
    pairs=st["snapshot"]["markets"];snaps=plan(cache,pairs);w=paper.wallet();gaps=[]
    btc=hist["assets"]["BTC"]["bars"]
    for d in snaps:
        if d not in btc:raise ValueError("missing BTC day "+d)
    for d,snap in snaps.items():
        prev=str(date.fromisoformat(d)-timedelta(days=1));books={}
        targets={"BTC"}|set(w["positions"])|set(snap["candidates"])
        for s in sorted(targets):
            a=hist["assets"].get(s)
            if not a:continue
            b=proxy(a["bars"].get(d),a["bars"].get(prev),d,s,a["instrument_id"])
            if b:books[s]=b
            else:gaps.append({"day":d,"asset":s})
        if "BTC" not in books:raise ValueError("missing BTC historical execution proxy "+d)
        old=len(w["trades"]);paper.reference(w,snap,pairs,books,d)
        for t in w["trades"][old:]:t["phase"]="retrospective";t["reason"]="Historical algorithmic replay: "+t["reason"]
        w["history"][-1].update(phase="retrospective",timestamp=d+"T00:00:00+00:00")
    if any(x["stale"] for x in w["history"][-1:]):raise ValueError("stale cutover holdings")
    new=copy.deepcopy(st)
    new["pre_replay"]={"reference":st["reference"],"agent":st["agent"],"snapshot":st["snapshot"],"decisions":st["decisions"]}
    new["reference"]=copy.deepcopy(w);new["agent"]=copy.deepcopy(w);new["decisions"]=[]
    new["replay"]={"start":str(START),"end":str(CUTOVER-timedelta(days=1)),"live_from":str(CUTOVER),"computed_at":paper.now().isoformat(),"agent_seed":"identical algorithmic replay; not LLM decisions","historical_fee":paper.FEE,"historical_execution_allowance_per_side":SLIP,"historical_price_source":hist["source"],"historical_depth":"1% prior daily base volume, estimated","catalog":"current NDAX catalog projected backwards","gaps":gaps,"seed_equity_cad":w["history"][-1]["equity_cad"],"seed_cash":w["cash"],"seed_positions":list(w["positions"]),"seed_trades":len(w["trades"])}
    return new
def main():
    if sys.argv[1]=="collect":collect();return
    st=json.loads(paper.STATE.read_text())
    if st.get("replay"):print("REPLAY already initialized");return
    cache=json.loads(paper.CANDLES.read_text());hist=json.loads(HISTORY.read_text())
    n=replay(st,cache,hist)
    atomic_json(paper.STATE,n)
    # Run today's genuine observed snapshot from the replayed holdings.
    sys.argv=[sys.argv[0],"snapshot"];paper.main()
    n=json.loads(paper.STATE.read_text())
    for k in ("reference","agent"):
        if k=="reference" and n[k]["history"][-1].get("stale"):raise ValueError("live cutover position has stale quote")
    print("REPLAY VERIFIED",json.dumps(n["replay"]),flush=True)
if __name__=="__main__":main()
