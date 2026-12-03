"""Fast, fixed literature-inspired strategies. Not exact paper replications."""
from datetime import date,timedelta
import time,json
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news,TRADE_START
from .formulas import make_data,FEATURES,lag,roll,crossrank,save_json
from .defensive import protect
from .adaptive import execute,summarize
from .seeds import period_dates

START=date(2025,1,1)
VERSION="1.5-recipes"

def ema(x,n):
    y=np.full(len(x),np.nan);v=None
    for i,a in enumerate(x):
        if not np.isfinite(a):continue
        v=a if v is None else v+2/(n+1)*(a-v)
        y[i]=v
    return y

def stateful(x,enter,leave):
    state=False;out=[]
    for v in x:
        if np.isfinite(v):
            if v>enter:state=True
            elif v<leave:state=False
        out.append(state)
    return np.array(out)

def recipes(data,market):
    d=protect(data,"guard");dates=d["dates"];btc=d["btc"];m=len(d["symbols"])
    close=np.full(d["open"].shape,np.nan)
    for j,s in enumerate(d["symbols"]):
        for day,b in market[s].items():
            if day in d["di"]:close[d["di"][day],j]=b[1]
    f={n:d["matrix"][:,k,:] for k,n in enumerate(FEATURES)}
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(close);r=lc-lag(lc,1)
        past=lag(r,1);br=r[:,btc]
        beta=roll(r*np.broadcast_to(br[:,None],r.shape),90)-roll(r,90)*roll(np.broadcast_to(br[:,None],r.shape),90)
        var=roll(np.broadcast_to(br[:,None]**2,r.shape),90)-roll(np.broadcast_to(br[:,None],r.shape),90)**2
        beta=np.clip(beta/np.maximum(var,1e-10),-3,5)
        residual=r-lag(beta,1)*br[:,None]
        res7=crossrank(lag(roll(residual,7),1),d["eligible"])
        res30=crossrank(lag(roll(residual,30),1),d["eligible"])
        btc30=lag(lc[:,btc:btc+1]-lag(lc[:,btc:btc+1],30),1)[:,0]
        btc7=lag(lc[:,btc:btc+1]-lag(lc[:,btc:btc+1],7),1)[:,0]
        dev=lag((close[:,btc:btc+1]/ema(close[:,btc],65)[:,None]-1),1)[:,0]
    trend=stateful(dev,.02,-.02);wide=stateful(dev,.05,-.05)
    ones=np.ones(len(dates));bull=(btc30>0).astype(float);breadth=(d["breadth"]>.5).astype(float)
    specs=[]
    def add(name,source,score,gate=ones,kind="all",cadence=7,n=10):
        specs.append(dict(name=name,source=source,score=score,gate=gate,kind=kind,cadence=cadence,n=n))
    # No random coefficient search: each recipe represents a named mechanism.
    add("liquidity","baseline",f["liquidity"],cadence=30)
    add("low_volatility","A05/A06", -f["vol30"],cadence=30)
    add("momentum_7","A01/A15",f["momentum_7"])
    add("momentum_30","A01/A15",f["momentum_30"])
    add("momentum_90","A01/A15",f["momentum_90"],cadence=30)
    add("reversal_1_liquid_bottom","A02",-f["momentum_1"],kind="lowliq",cadence=1)
    add("momentum_1_liquid_top","A02",f["momentum_1"],kind="highliq",cadence=1)
    add("reversal_1_all","A02",-f["momentum_1"],cadence=1)
    add("momentum_1_all","A02",f["momentum_1"],cadence=1)
    add("residual_7","A03/A04-inspired",res7)
    add("residual_30","A03/A04-inspired",res30,cadence=30)
    add("residual_reversal","A03/A04-inspired",-res7)
    add("lowvol_momentum","A05/A06",f["momentum_90"]-f["vol30"],cadence=30)
    add("liquid_momentum","A02/A06",f["momentum_30"]+f["liquidity"])
    add("volume_breakout","A15-inspired",f["volume7"]+f["momentum_7"]-f["vol90"])
    add("attention_momentum","A15-inspired",f["news7"]+f["momentum_7"])
    add("attention_reversal","A15-inspired",f["news7"]-f["momentum_7"])
    add("attention_delta","A15-inspired",f["news1"]-f["news30"]+f["volume7"])
    add("defensive_uncorrelated","K03-inspired",-f["vol30"]-f["corr90"]+f["momentum_90"],cadence=30)
    add("quiet_breakout","K03-inspired",f["momentum_3"]-f["vol90"]+f["volume7"])
    add("btc_trend_65","C01 approximation",None,trend,kind="btc",cadence=1,n=1)
    add("btc_trend_65_wide","C01 approximation",None,wide,kind="btc",cadence=1,n=1)
    add("btc_momentum_30","A15",None,bull,kind="btc",cadence=1,n=1)
    add("btc_momentum_7","A15",None,(btc7>0).astype(float),kind="btc",cadence=1,n=1)
    # Explicit hybridizations: same underlying ranking with different market gates.
    for name,source,score in (("lowvol_momentum","A05/A06",f["momentum_90"]-f["vol30"]),("residual","A03-inspired",res7),("liquid_momentum","A02/A06",f["momentum_30"]+f["liquidity"]),("quiet_breakout","K03-inspired",f["momentum_3"]-f["vol90"]+f["volume7"])):
        for g,gate in (("btc_trend",trend),("breadth",breadth)):
            add(name+"_"+g,source+" + market gate",score,gate)
    return d,specs

def target(data,spec,i):
    ex=float(spec["gate"][i])
    if not ex:return {}
    if spec["kind"]=="btc":return {"BTCUSDT":ex} if np.isfinite(data["open"][i,data["btc"]]) else {}
    ok=data["eligible"][i]&np.isfinite(data["open"][i])
    ids=np.flatnonzero(ok)
    if spec["kind"] in ("lowliq","highliq") and len(ids):
        order=ids[np.lexsort((ids,data["liquidity"][i,ids]))];n=max(1,len(order)//3)
        ids=order[:n] if spec["kind"]=="lowliq" else order[-n:]
    score=spec["score"][i,ids];good=np.isfinite(score);ids=ids[good];score=score[good]
    picks=ids[np.lexsort((ids,-score))[:spec["n"]]]
    return {data["symbols"][j]:ex/spec["n"] for j in picks}

def main():
    t=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    data,specs=recipes(make_data(market,news,end),market);rows=[]
    # Report every named recipe. No selection by realized results.
    for s in specs:
        phases=[]
        # Seven phases for weekly/monthly, daily is a single deterministic schedule.
        for p in range(min(s["cadence"],7)):
            a=START+timedelta(days=p);ds=period_dates(a,end,s["cadence"])[:-1]
            targets={day:target(data,s,data["di"][day]) for day in ds}
            r=summarize(execute(market,targets,a,end,cadence=s["cadence"]),a,end,[])
            stress=execute(market,targets,a,end,cadence=s["cadence"],fee=.008,curve=False)
            phases.append({"phase":p,"final":r["final"],"drawdown":r["drawdown_pct"],"2025":r["2025_return_pct"],"2026":r["2026_return_pct"],"fees":r["fees"],"stress":stress["final"],"exposure":float(np.mean([sum(x.values()) for x in targets.values()]))})
        row={"name":s["name"],"source":s["source"],"cadence":s["cadence"],"phases":phases,"worst":min(x["final"] for x in phases)}
        for k in ("final","drawdown","2025","2026","fees","stress","exposure"):row[k]=float(np.median([x[k] for x in phases]))
        rows.append(row);print("RECIPE",json.dumps({k:v for k,v in row.items() if k!="phases"}),flush=True)
    btc=execute(market,{str(START):{"BTCUSDT":1.}},START,end,cadence=10000,curve=False)
    save_json(SITE/"recipes.json",{"version":VERSION,"market":meta,"news":nmeta,"rows":rows,"btc":btc["final"],"cash":1000,"methodology":"Named fixed recipes inspired by corpus, not exact paper replications. Daily causal features, next-open execution, >=1M prior liquidity and partial delisting guard. Alt baskets 10% target per asset, BTC-only timing may be 100% BTC. Daily one phase, weekly/monthly seven offsets. No new data acquisition; 2025–26 already explored, descriptive only. Residual momentum is a daily pilot, not cross-asset minute LASSO. News counts/scores proxy attention, not independent external attention data."})
    print("RECIPES VERIFIED",len(rows),"seconds",round(time.monotonic()-t,2),flush=True)
if __name__=="__main__":main()
