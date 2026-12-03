"""V0.9: discover interpretable nonlinear predictive conditions, offline."""
import argparse,json,math,time,itertools
from pathlib import Path
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news,TRADE_START
from .formulas import make_data,FEATURES,save_json
from .seeds import exact,period_dates,TRAIN,VALID,TEST,FEE,SLIP

VERSION="0.9"
HORIZONS=(1,3,7,14,30)
COST=(1-FEE)*(1-SLIP)/((1+FEE)*(1+SLIP))
MIN_EVENTS=150; MIN_DAYS=45; MIN_SYMBOLS=15
# Feature ranks [-1,1]. Neutral values, including missing ranks, never trigger.
ATOMS=[(i,sign,cut) for i in range(len(FEATURES)) for sign in (-1,1) for cut in (.33,.67)]
ATOMS += [(len(FEATURES),-1,.35),(len(FEATURES),1,.55),(len(FEATURES),1,.7)]

def label(atom):
    i,s,t=ATOMS[atom]
    if i==len(FEATURES): return "breadth "+("<=" if s<0 else ">=")+" "+str(t)
    return FEATURES[i]+" "+("<=" if s<0 else ">=")+" "+str(round(s*t,2))

def atom_matrix(data,ix,jx):
    out=[]
    for i,s,t in ATOMS:
        if i==len(FEATURES): v=data["breadth"][ix]; out.append(v<=t if s<0 else v>=t)
        else: out.append(s*data["matrix"][ix,i,jx]>=t)
    return np.asarray(out,dtype=bool)

def prepare(data,a,b,h):
    """Entries at open, known prior features; labels never cross the period boundary.
    A missing exit is valued at zero, not dropped (conservative liquidation stress).
    """
    dates=data["dates"]; op=data["open"]; lo=data["di"][str(a)]; hi=data["di"][str(b)]
    ix,jx=np.nonzero(data["eligible"][lo:hi-h+1]&np.isfinite(op[lo:hi-h+1])&(op[lo:hi-h+1]>0))
    ix=ix+lo
    alt=jx!=data["btc"];ix=ix[alt];jx=jx[alt]
    exitp=op[ix+h,jx]; missing=~np.isfinite(exitp)|(exitp<=0)
    net=np.where(missing,0.,exitp)/op[ix,jx]*COST-1
    btc=op[ix+h,data["btc"]]/op[ix,data["btc"]]*COST-1
    if not np.all(np.isfinite(btc)): raise ValueError("missing BTC benchmark")
    # Cap extreme positive returns only in the signal-screening statistic.
    # Portfolio simulation below uses unmodified prices.
    net_clip=np.minimum(net,1.)
    counts=np.bincount(ix,minlength=len(dates))
    avg=np.bincount(ix,weights=net_clip,minlength=len(dates))/np.maximum(1,counts)
    relative=net_clip-avg[ix]; relative_btc=net_clip-np.minimum(btc,1.)
    months=np.array([int(d[:4])*12+int(d[5:7]) for d in dates])
    months-=months.min()
    return {"atoms":atom_matrix(data,ix,jx),"day":ix,"symbol":jx,"net":net,"clipped":net_clip,
            "relative":relative,"relative_btc":relative_btc,"missing":missing,
            "months":months,"days":len(dates),"total":len(ix)}

def stats(p,rule,min_events=MIN_EVENTS,min_days=MIN_DAYS,min_symbols=MIN_SYMBOLS):
    mask=p["atoms"][rule[0]].copy()
    for i in rule[1:]:mask &= p["atoms"][i]
    n=int(mask.sum())
    if n<min_events:return None
    day=p["day"][mask]; sym=p["symbol"][mask]
    counts=np.bincount(day,minlength=p["days"]); active=counts>0; nd=int(active.sum())
    ns=len(np.unique(sym))
    if nd<min_days or ns<min_symbols:return None
    def daily(key):
        return np.bincount(day,weights=p[key][mask],minlength=p["days"])[active]/counts[active]
    raw=daily("net"); clipped=daily("clipped"); rel=daily("relative"); btc=daily("relative_btc")
    # Each active date has equal weight; months also equally weighted.
    mo=p["months"][active]; mc=np.bincount(mo); valid=mc>0
    monthly=[]
    for x in (clipped,rel,btc):
        monthly.append(np.bincount(mo,weights=x,minlength=len(mc))[valid]/mc[valid])
    # Demand positive absolute and relative edge, reward breadth across time.
    edge=np.minimum.reduce(monthly)
    score=.5*np.median(edge)+.5*np.quantile(edge,.2)
    return {"events":n,"days":nd,"symbols":ns,"months":int(valid.sum()),"score":float(score),
       "net_pct":float(100*raw.mean()),"net_clipped_pct":float(100*clipped.mean()),
       "excess_market_pp":float(100*rel.mean()),"excess_btc_pp":float(100*btc.mean()),
       "hit_rate":float(np.mean(p["net"][mask]>0)),"positive_month_fraction":float(np.mean(edge>0)),
       "missing_exit_fraction":float(p["missing"][mask].mean()),
       "monthly_edge_p20_pct":float(100*np.quantile(edge,.2))}

def rules():
    yield from ((i,) for i in range(len(ATOMS)))
    for i,j in itertools.combinations(range(len(ATOMS)),2):
        if ATOMS[i][0]!=ATOMS[j][0]:yield (i,j)

def triples(ranked):
    seen=set()
    for pair in ranked:
        if len(pair)!=2:continue
        used={ATOMS[i][0] for i in pair}
        for j in range(len(ATOMS)):
            if ATOMS[j][0] in used:continue
            rule=tuple(sorted((*pair,j)))
            if rule not in seen:seen.add(rule);yield rule

def score_key(item):
    return (-item[1]["score"],item[0])

def discover(train,validation):
    screened={}; tested=0
    for rule in rules():
        tested+=1;x=stats(train,rule)
        if x is not None:screened[rule]=x
    best_pairs=[r for r,s in sorted(screened.items(),key=score_key) if len(r)==2][:24]
    for rule in triples(best_pairs):
        tested+=1;x=stats(train,rule)
        if x is not None:screened[rule]=x
    # No test-period labels are used for either shortlist or locks.
    checked=[]
    for rule,t in sorted(screened.items(),key=score_key)[:160]:
        v=stats(validation,rule)
        if v is not None:checked.append({"rule":list(rule),"description":[label(i) for i in rule],"train":t,"validation":v,
          "selection_score":min(t["score"],v["score"])})
    checked.sort(key=lambda x:(-x["selection_score"],x["rule"]))
    # Do not force negative-edge rules into the final portfolio test.
    locked=[x for x in checked if x["selection_score"]>0][:12]
    return tested,screened,checked,locked

def target(data,i,rule,max_assets=25):
    ok=data["eligible"][i].copy()&np.isfinite(data["open"][i])&(data["open"][i]>0)
    ok[data["btc"]]=False
    j=np.flatnonzero(ok)
    if not len(j):return {}
    mat=atom_matrix(data,np.full(len(j),i,dtype=int),j)
    j=j[np.all(mat[list(rule)],axis=0)]
    # Liquidity known before entry; no rank by future return.
    order=np.lexsort((j,-data["liquidity"][i,j]))
    j=j[order][:max_assets]
    w=min(.2,1/max(1,len(j)))
    return {data["symbols"][k]:w for k in j}

def portfolio(market,data,rule,h,a,b):
    # All phases share the terminal date. Cash until first entry.
    if (b-a).days<h:raise ValueError("period too short")
    rows=[];w=np.zeros((3,10));w[:,0]=1.
    # Precompute daily targets once, then reuse across phases.
    baskets={};reg={}
    for day in period_dates(a,b,1)[:-1]:
        baskets[day]=[target(data,data["di"][day],rule)]+[{}]*9;reg[day]=0
    for phase in range(h):
        r=exact(market,baskets,reg,a+timedelta(days=phase),b,h,w,keep_curve=False)
        rows.append({"phase":phase,"final":r["final"],"drawdown_pct":r["drawdown_pct"],"trades":r["trades"]})
    x=np.array([r["final"] for r in rows])
    return {"median":float(np.median(x)),"worst":float(x.min()),"best":float(x.max()),
       "positive_fraction":float(np.mean(x>1000)),"median_drawdown":float(np.median([r["drawdown_pct"] for r in rows])),"phases":rows}

def validate(obj,h,meta=None,nmeta=None):
    if obj["version"]!=VERSION or obj["horizon"]!=h or obj["tested"]<len(list(rules())):raise ValueError("bad checkpoint")
    if meta is not None and (obj["market"]!=meta or obj["news"]!=nmeta):raise ValueError("snapshot mismatch")
    if len(obj["locked"])>12 or len(obj["screen"])!=obj["supported"]:raise ValueError("bad counts")
    for r in obj["locked"]:
        if r["selection_score"]<=0:raise ValueError("negative locked edge")
        for p in ("train","validation","test","observed_2026","continuous"):
            if len(r["portfolio"][p]["phases"])!=h:raise ValueError("missing phase")
    return obj

def main():
    p=argparse.ArgumentParser();p.add_argument("horizon",type=int,choices=HORIZONS);p.add_argument("--output",default="signal-output/signal-horizon.json")
    args=p.parse_args();h=args.horizon;path=Path(args.output);t=time.monotonic()
    market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    if path.exists():
        validate(json.loads(path.read_text()),h,meta,nmeta);print("RESUME",h,flush=True);return
    data=make_data(market,news,end)
    # Purge end labels at year boundaries: prior period never uses opening of next year.
    periods={"train":(TRAIN[0],TRAIN[1]-timedelta(days=1)),
      "validation":(VALID[0],VALID[1]-timedelta(days=1)),
      "test":(TEST[0],TEST[1]-timedelta(days=1)),"observed_2026":(TEST[1],end),"continuous":(TRADE_START,end)}
    tr=prepare(data,*periods["train"],h);va=prepare(data,*periods["validation"],h)
    tested,screen,checked,locked=discover(tr,va)
    print("DISCOVERY",h,"tested",tested,"supported",len(screen),"checked",len(checked),"locked",len(locked),flush=True)
    # Locks now fixed. Open the later label arrays only after discovery.
    later={k:prepare(data,*periods[k],h) for k in ("test","observed_2026")}
    btc={k:1000*market["BTCUSDT"][str(b)][0]/market["BTCUSDT"][str(a)][0]/(1+FEE)/(1+SLIP) for k,(a,b) in periods.items()}
    for r in locked:
        rule=tuple(r["rule"])
        for k,v in later.items():r[k]=stats(v,rule,min_events=1,min_days=1,min_symbols=1)
        r["portfolio"]={k:portfolio(market,data,rule,h,*p) for k,p in periods.items()}
        print("SIGNAL",h," & ".join(r["description"]),"selection",round(r["selection_score"]*100,3),
              "2025",r["test"],"2026",r["observed_2026"],"portfolio",[(k,round(v["median"],2),round(v["worst"],2)) for k,v in r["portfolio"].items()],flush=True)
    result={"version":VERSION,"horizon":h,"market":meta,"news":nmeta,"tested":tested,"supported":len(screen),
      "screen":[{"rule":list(k),"train":v} for k,v in sorted(screen.items())],"checked":checked,"locked":locked,"btc":btc,
      "seconds":time.monotonic()-t}
    path.parent.mkdir(parents=True,exist_ok=True);save_json(path,result);validate(json.loads(path.read_text()),h,meta,nmeta)
    print("HORIZON VERIFIED",h,"tested",tested,"locked",len(locked),"seconds",round(time.monotonic()-t,2),flush=True)
if __name__=="__main__":main()
