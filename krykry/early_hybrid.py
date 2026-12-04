"""First locked evaluation of the existing hybrid on 2020–22. No fitting."""
import json,math,time
from datetime import date,timedelta
from collections import Counter
import numpy as np
from .settings import DATA,SITE,days
from .storage import digest
from .history import market_gaps
from .formulas import make_data,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising,forward,stats
from .shock_hybrid import run,NAMES
from .hybrid_rolling import compact,metrics,one_window,summarize,paired,HORIZONS,NAMES as ROLL_NAMES
FIRST=date(2020,1,1);START=date(2020,3,7);END=date(2022,12,31)
HASHES={2020:"17bf9f90981c1b0d3adcad17710a7d939fe7d9e8f8ceaaa8258da7f625d2ca68",2021:"bc33dbaacfe8b12acb0d2de425d2c3da8590a7b5a920ecc65d37c8a0d0a806e4",2022:"9adb1faf6bec8199f8f897d9dfd38aca812ae02c967acad2c05f57ed2942e5ae"}

def load(root):
    result={};sources=[]
    for y,h in HASHES.items():
        folder=root/"history"/"market"/str(y)
        m=json.loads((folder/"manifest.json").read_text());s=json.loads((folder/"market.json").read_text())
        a,b=date(y,1,1),date(y,12,31)
        if not m["complete"] or m["start"]!=str(a) or m["end"]!=str(b) or m["sha256"]!=h or digest(s)!=h:raise ValueError("invalid frozen shard "+str(y))
        counts=Counter()
        for symbol,bars in s.items():
            dest=result.setdefault(symbol,{})
            for d,v in bars.items():
                if not str(a)<=d<=str(b) or d in dest or len(v)!=3 or not all(math.isfinite(x) for x in v) or min(v[:2])<=0 or v[2]<0:raise ValueError("invalid bar "+symbol+" "+d)
                dest[d]=v;counts[d]+=1
        if sum(counts.values())!=m["bars"] or market_gaps(counts,s.get("BTCUSDT",{}),a,b):raise ValueError("coverage failure "+str(y))
        sources.append({"year":y,"bars":m["bars"],"pairs":len(s),"sha256":h})
    assert sum(len(v) for v in result.values())==248517
    return result,sources

def prepare(market):
    d=protect(make_data(market,{},END,first=FIRST),"guard")
    op=d["open"];close=np.full_like(op,np.nan);volume=close.copy();forced=np.zeros(op.shape,bool);btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            i=d["di"][day];close[i,j]=v[1];volume[i,j]=v[2]
        if s in EVENTS and EVENTS[s]<=str(END):
            forced[d["di"][max(EVENTS[s],str(FIRST))]:,j]=True
    e=d["eligible"].copy();e[:,btc]=False;x=features(close,volume,e)
    active=e&(x["a3"]<=np.log(.95))&(x["shock"]<=-2)
    events=rising(active)&np.isfinite(op)&(op>0)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    events[:d["di"][str(START)]]=False
    return d,op,events,-x["shock"],forced,gates(close)["asym5_2"][:,btc]

def main():
    t=time.monotonic();market,sources=load(DATA)
    d,op,ev,score,forced,gate=prepare(market)
    btc=d["btc"];dates=np.array(d["dates"]);first=d["di"][str(START)];last=d["di"][str(END)]
    full=(op,ev,score,forced,btc);args=compact(*full)
    np.testing.assert_allclose(run(*full,gate,first,last,"dynamic")["curve"],run(*args,gate,first,last,"dynamic")["curve"],rtol=1e-10,atol=1e-8)
    ret=forward(op,3);event_audit=[]
    for y in (2020,2021,2022):
        mask=ev&(np.char.startswith(dates,str(y)))[:,None]&(np.arange(len(op))+3<len(op))[:,None]
        v=ret[mask];event_audit.append({"year":y,"events":int(mask.sum()),"days":int(mask.any(axis=1).sum()),"missing":int((~np.isfinite(v)).sum()),"observed":stats(v),"missing_zero":stats(np.where(np.isfinite(v),v,-1))})
    print("EARLY EVENTS",json.dumps(event_audit),flush=True)
    periods=[]
    for a,b in [(START,END),(START,date(2021,1,1)),(date(2021,1,1),date(2022,1,1)),(date(2022,1,1),END)]:
        i,j=d["di"][str(a)],d["di"][str(b)];rows=[]
        for name in NAMES:
            r=run(*full,gate,i,j,name,trace=name in ("dynamic","shock_only"))
            stress=run(*args,gate,i,j,name,fee=.008)
            cv=r.pop("curve");w=r.pop("weights");log=r.pop("log")
            final,dd=metrics(cv)
            r.update(name=name,final=final,dd=dd,stress=float(stress["curve"][-1]),btc_weight=float(w[:,0].mean()),alt_weight=float(w[:,1].mean()),curve=cv.tolist(),trades_log=[{"date":str(dates[x[0]]),"symbol":d["symbols"][x[1]],"side":x[2],"cash":x[3],"due":int(x[4])} for x in log])
            rows.append(r)
        periods.append({"start":str(a),"end":str(b),"rows":rows})
        print("EARLY PORTFOLIO",str(a),str(b),json.dumps([{k:v for k,v in r.items() if k not in ("curve","trades_log")} for r in rows]),flush=True)
    horizons=[]
    for h in HORIZONS:
        windows=[]
        for i in range(first,last-h+1):
            values=one_window(args,gate,i,h)
            windows.append({"start":str(dates[i]),"end":str(dates[i+h]),"values":{k:list(v) for k,v in values.items()}})
        cohorts={}
        for label in ("all","2020","2021","2022"):
            rr=[r for r in windows if label=="all" or r["start"].startswith(label)]
            if not rr:continue
            vals={k:[r["values"][k] for r in rr] for k in ROLL_NAMES}
            s={k:summarize(v) for k,v in vals.items()}
            pairs={"dynamic_vs_hold":paired(vals["dynamic"],vals["btc_hold"]),"dynamic_vs_ema":paired(vals["dynamic"],vals["btc_ema"]),"stress_vs_ema":paired(vals["dynamic_stress"],vals["btc_ema_stress"])}
            cohorts[label]={"n":len(rr),"stats":s,"pairs":pairs}
            print("EARLY ROLLING",h,label,json.dumps(cohorts[label]),flush=True)
        horizons.append({"horizon":h,"cohorts":cohorts,"windows":windows})
    save_json(SITE/"early-hybrid.json",{"periods":periods,"horizons":horizons,"event_audit":event_audit,"sources":sources,"methodology":"Locked 2023–26 hybrid (commit 209c2ec), first evaluation on 2020–22 daily spot archives. Same original engine, eligibility, 20M liquidity, 5% decline, fresh 2-sigma event filtered at 3 sigma, 3-day holding, 10% positions, BTC EMA65 +5/-2, fees/slippage unchanged. Start March 7 2020 after warmup from Jan 1, alt events enabled at that same date; original May 2023 cutoff was dataset-specific, not a trading filter. No earlier delisting announcements in four-entry legacy ledger, no new hindsight exclusions or news use. No parameter tuning. 2020 partial and 2022 final Dec 31 open; annual reset, not continuous annual returns. BTC marked at end, scheduled shock exits executed. Rolling windows same known-horizon convention as previous audit, overlap and not independent. Retrospective earlier-period holdout, not a forward live test."})
    print("EARLY VERIFIED",len(periods)*len(NAMES),"portfolio comparisons",sum(len(r["windows"]) for r in horizons),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
