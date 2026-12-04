"""V0.6: 100,000 seeded cross-sectional selection formulas, offline only."""
import math,time,json
from datetime import date,timedelta
from collections import defaultdict
import numpy as np
from .settings import DATA,SITE,days
from .storage import atomic_json
from .multiyear import merge_market,merge_news,FIRST,TRADE_START
from .seeds import exact,period_dates,FEE,SLIP,TRAIN,VALID,TEST

FAMILIES=("no_btc","btc_cap5","free","low_correlation","dynamic_exposure")
PER_FAMILY=20000
HORIZONS=(1,3,7,14,30,60,90,180)
FEATURES=tuple("momentum_"+str(x) for x in HORIZONS)+("vol7","vol30","vol90","acceleration","volume7","volume30","liquidity","corr30","corr90","news1","news7","news30")
CADENCES=(1,7,14,30)
COUNTS=(1,5,10,25,50,100)

def roll(x,n):
    ok=np.isfinite(x)
    s=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(np.where(ok,x,0.),axis=0)])
    c=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(ok,axis=0)])
    idx=np.arange(1,len(x)+1); lo=np.maximum(0,idx-n)
    count=c[idx]-c[lo]
    out=(s[idx]-s[lo])/np.maximum(1,count)
    return np.where(count==n,out,np.nan)

def lag(x,n):
    out=np.full_like(x,np.nan)
    if n<len(x): out[n:]=x[:-n]
    return out

def crossrank(x,eligible):
    """Average percentile rank; missing features neutral, not zero-rank."""
    out=np.zeros(x.shape,dtype=np.float32)
    for i,row in enumerate(x):
        inds=np.flatnonzero(eligible[i]&np.isfinite(row))
        if len(inds)<2: continue
        _,inverse,counts=np.unique(row[inds],return_inverse=True,return_counts=True)
        r=(np.cumsum(counts)-(counts+1)/2)/(len(inds)-1)
        out[i,inds]=2*r[inverse]-1
    return out

def make_data(market,news,end,first=FIRST):
    dates=list(days(first,end)); di={d:i for i,d in enumerate(dates)}
    symbols=sorted(market); si={s:i for i,s in enumerate(symbols)}; btc=si["BTCUSDT"]
    shape=(len(dates),len(symbols)); op=np.full(shape,np.nan); close=op.copy(); q=op.copy(); ns=np.zeros(shape)
    for s,bars in market.items():
        j=si[s]
        for d,b in bars.items():
            if d in di: op[di[d],j],close[di[d],j],q[di[d],j]=b
    for d,vals in news.items():
        if d in di:
            for s,v in vals.items():
                if s in si: ns[di[d],si[s]]=v
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(close); daily=lc-lag(lc,1)
        mom=[lag(lc-lag(lc,h),1) for h in HORIZONS]
        vol=[lag(np.sqrt(np.maximum(0.,roll(daily*daily,h)-roll(daily,h)**2)),1) for h in (7,30,90)]
        liquidity=lag(roll(q,30),1)
        volume=[lag(q/roll(q,h),1) for h in (7,30)]
        corr=[]
        br=np.broadcast_to(daily[:,btc:btc+1],shape)
        for h in (30,90):
            # Pairwise complete rolling windows; never fill missing price changes.
            bx=np.where(np.isfinite(daily),br,np.nan)
            av=roll(daily,h); bv=roll(bx,h)
            denom=np.sqrt(np.maximum(0.,roll(daily*daily,h)-av*av)*np.maximum(0.,roll(bx*bx,h)-bv*bv))
            corr.append(lag(np.clip((roll(daily*bx,h)-av*bv)/denom,-1,1),1))
    eligible=np.isfinite(mom[4])&np.isfinite(liquidity)&(liquidity>=100000)
    breadth=np.sum(eligible&(mom[4]>0),axis=1)/np.maximum(1,eligible.sum(axis=1))
    raw=mom+vol+[mom[2]-mom[4]*7/30]+volume+[liquidity]+corr+[lag(roll(ns,h),1) for h in (1,7,30)]
    matrix=np.stack([crossrank(x,eligible) for x in raw],axis=1)
    # Market-open observations are execution feasibility, not ranking features.
    return {"dates":dates,"di":di,"symbols":symbols,"btc":btc,"open":op,"matrix":matrix,"eligible":eligible,
            "breadth":breadth,"corr":corr[0],"liquidity":liquidity}

def config(family,seed):
    fid=FAMILIES.index(family)
    rng=np.random.Generator(np.random.PCG64(fid*PER_FAMILY+seed))
    cadence=int(rng.choice(CADENCES,p=[.05,.45,.30,.20]))
    n=int(rng.choice(COUNTS))
    weights=rng.normal(size=len(FEATURES))
    weights[rng.random(len(weights))<rng.uniform(.2,.8)]=0
    if not np.any(weights): weights[int(rng.integers(len(weights)))]=1
    if family=="low_correlation": weights[FEATURES.index("corr30")]=-abs(weights[FEATURES.index("corr30")])-.5
    weights=(weights/np.sum(np.abs(weights))).astype(np.float32)
    # Keep the gate independent of future performance, with cash allowed.
    if family=="dynamic_exposure":
        cuts=sorted(rng.uniform(.15,.8,2)); exposure=sorted(rng.uniform(0,1,3))
        if seed%5==0: exposure[0]=0.
        if seed%7==0: exposure[2]=1.
    else:
        cuts=[.35,.55]; exposure=[float(rng.uniform(.65,1.))]*3
    return {"seed":seed,"family":family,"cadence":cadence,"n":n,"weights":weights,
            "cuts":cuts,"exposure":exposure,"corr_max":float(rng.uniform(.2,.65)) if family=="low_correlation" else 1.}

def eligible_for(data,i,family,correlation):
    eligible=data["eligible"][i].copy()
    if family in ("no_btc","low_correlation","dynamic_exposure"): eligible[data["btc"]]=False
    if family=="low_correlation":
        eligible &= np.isfinite(data["corr"][i])&(np.abs(data["corr"][i])<=correlation)
    return eligible

def exposure_at(c,breadth):
    return c["exposure"][int(breadth>=c["cuts"][0])+int(breadth>=c["cuts"][1])]

def target_one(data,i,c,execution_i=None):
    if execution_i is None: execution_i=i
    ok=eligible_for(data,i,c["family"],c["corr_max"])&np.isfinite(data["open"][execution_i])
    score=c["weights"]@data["matrix"][i]
    order=np.lexsort((np.arange(len(score)),-score))
    picks=order[ok[order]][:c["n"]]
    weight=exposure_at(c,data["breadth"][i])/c["n"]
    return {data["symbols"][j]:min(weight,.05) if c["family"]=="btc_cap5" and j==data["btc"] else weight for j in picks}

def end_marks(op,i):
    mark=op[i].copy()
    for k in range(1,4):
        if i>=k: mark=np.where(np.isfinite(mark),mark,op[i-k])
    return np.nan_to_num(mark,nan=0.)

def screen_group(data,configs,a,b):
    """Matrix scoring + vectorized top-k selection + approximate target turnover."""
    n=configs[0]["n"]; cadence=configs[0]["cadence"]; family=configs[0]["family"]
    ds=period_dates(a,b,cadence); ids=[data["di"][d] for d in ds]
    w=np.stack([c["weights"] for c in configs])
    cuts=np.asarray([c["cuts"] for c in configs]); ex=np.asarray([c["exposure"] for c in configs])
    cm=np.asarray([c["corr_max"] for c in configs])
    k=len(configs); m=len(data["symbols"])
    old=np.zeros((k,m),np.float32); log=np.zeros(k); peak=np.zeros(k); dd=np.zeros(k)
    rr=np.arange(k)
    for i,j in zip(ids,ids[1:]):
        score=w@data["matrix"][i]
        eligible=data["eligible"][i]&np.isfinite(data["open"][i])
        if family in ("no_btc","low_correlation","dynamic_exposure"): eligible=eligible.copy(); eligible[data["btc"]]=False
        ok=np.broadcast_to(eligible,(k,m))
        if family=="low_correlation":
            ok=ok&np.isfinite(data["corr"][i])[None,:]&(np.abs(data["corr"][i])[None,:]<=cm[:,None])
        score=np.where(ok,score,-np.inf)
        # Deterministic tie break matches exact selection for equal scores.
        score=score.astype(np.float64)-np.arange(m)[None,:]*1e-12
        picks=np.argpartition(score,m-n,axis=1)[:,m-n:]
        valid=np.take_along_axis(ok,picks,axis=1)
        regime=(data["breadth"][i]>=cuts[:,0]).astype(int)+(data["breadth"][i]>=cuts[:,1]).astype(int)
        weight=np.broadcast_to((ex[rr,regime]/n)[:,None],picks.shape).copy()
        weight*=valid
        if family=="btc_cap5": weight=np.where(picks==data["btc"],np.minimum(weight,.05),weight)
        new=np.zeros_like(old); new[rr[:,None],picks]=weight
        mark=end_marks(data["open"],j)
        ret=np.divide(mark,data["open"][i],out=np.ones(m),where=np.isfinite(data["open"][i]))-1
        gross=np.sum(weight*ret[picks],axis=1)
        turnover=np.abs(new-old).sum(axis=1)
        log+=np.log(np.maximum(1e-9,1+gross-(FEE+SLIP)*turnover))
        peak=np.maximum(peak,log); dd=np.maximum(dd,1-np.exp(log-peak))
        old=new
    return log,dd

def screen(data,configs,a,b):
    groups=defaultdict(list)
    for c in configs: groups[(c["family"],c["cadence"],c["n"])].append(c)
    result={}
    for group in groups.values():
        for at in range(0,len(group),512):
            batch=group[at:at+512]; log,dd=screen_group(data,batch,a,b)
            for c,l,d in zip(batch,log,dd):
                result[c["seed"]]={"log":float(l),"dd":float(d),"score":float(l-.5*d)}
    return result

def verify(market,data,c,a,b,fee=FEE,lag=0,curve=False):
    # Reuse the per-asset execution simulator. One synthetic sleeve contains
    # the selected absolute weights; the other nine are empty.
    baskets={}; reg={}
    for d in period_dates(a,b,c["cadence"])[:-1]:
        i=data["di"][d]-lag
        signal_day=data["dates"][i]
        baskets[signal_day]=[target_one(data,i,c,data["di"][d])]+[{}]*9
        reg[signal_day]=0
    w=np.zeros((3,10)); w[:,0]=1
    return exact(market,baskets,reg,a,b,c["cadence"],w,fee=fee,keep_curve=curve,lag=lag)

def score_exact(r):
    return math.log(max(1e-9,r["final"])/1000)+.005*r["drawdown_pct"]

def native(value):
    """Normalize NumPy scalars/arrays recursively; reject unknown types in JSON."""
    if isinstance(value,np.generic): return native(value.item())
    if isinstance(value,np.ndarray): return native(value.tolist())
    if isinstance(value,dict): return {k:native(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [native(v) for v in value]
    return value

def serial(c):
    return native(c)

def save_json(path,value):
    atomic_json(path,native(value))

def restore_progress(root,meta,nmeta):
    p=root/"formulas.json"; q=root/"formula-screen.json"
    if not p.exists() and not q.exists(): return [],[]
    if not p.exists() or not q.exists(): raise ValueError("incomplete checkpoint pair; refusing silent recomputation")
    x=json.loads(p.read_text()); y=json.loads(q.read_text())
    families=x["families"]; rows=y["rows"]; count=len(families)*PER_FAMILY
    if (x["version"]!="0.6" or x["planned_count"]!=PER_FAMILY*len(FAMILIES)
        or x["features"]!=list(FEATURES) or x["market"]!=meta or x["news"]!=nmeta
        or x["count"]!=count or y["count"]!=count or len(rows)!=count
        or [f["family"] for f in families]!=list(FAMILIES[:len(families)])):
        raise ValueError("checkpoint does not match frozen inputs or formula protocol")
    for i,f in enumerate(families):
        group=rows[i*PER_FAMILY:(i+1)*PER_FAMILY]
        if len(f["locked"])!=12 or len(f["checked"])!=48 or any(r["family"]!=f["family"] or r["seed"]!=s for s,r in enumerate(group)):
            raise ValueError("invalid family checkpoint")
        for r in f["locked"]:
            if not all(k in r for k in ("train","validation","test","observed_2026","continuous","test_delay","test_high_fee")):
                raise ValueError("incomplete finalist")
    return families,rows


def main():
    t=time.monotonic()
    market,meta=merge_market(DATA); end=date.fromisoformat(meta["actual_end"]); news,nmeta=merge_news(DATA,end)
    data=make_data(market,news,end)
    print("FEATURES",len(FEATURES),len(data["symbols"]),len(data["dates"]),"seconds",round(time.monotonic()-t,2),flush=True)
    periods={"train":TRAIN,"validation":VALID,"test":TEST,"observed_2026":(TEST[1],end),"continuous":(TRADE_START,end)}
    btc={}
    for name,(a,b) in periods.items():
        x=market["BTCUSDT"][str(a)][0]; y=market["BTCUSDT"][str(b)][0]
        btc[name]=1000*y/x/(1+FEE)/(1+SLIP)
    output,all_rows=restore_progress(SITE,meta,nmeta)
    print("RESUME",len(output),"completed families,",len(all_rows),"saved scores",flush=True)
    for family in FAMILIES[len(output):]:
        started=time.monotonic()
        cfg=[config(family,s) for s in range(PER_FAMILY)]
        tr=screen(data,cfg,*TRAIN)
        shortlist=sorted(cfg,key=lambda c:(-tr[c["seed"]]["score"],c["seed"]))[:256]
        va=screen(data,shortlist,*VALID)
        ranked=sorted(shortlist,key=lambda c:(-min(tr[c["seed"]]["score"],va[c["seed"]]["score"]),c["seed"]))[:48]
        checked=[]
        for c in ranked:
            a=verify(market,data,c,*TRAIN); b=verify(market,data,c,*VALID)
            checked.append({"config":serial(c),"train":a,"validation":b,"selection_score":min(score_exact(a),score_exact(b))})
        locked=sorted(checked,key=lambda r:(-r["selection_score"],r["config"]["seed"]))[:12]
        # Save all training scores; validation exists only for shortlisted seeds.
        all_rows.extend({"family":family,"seed":s,"train":v,"validation":va.get(s)} for s,v in sorted(tr.items()))
        for r in locked:
            c=cfg[r["config"]["seed"]]
            for name in ("test","observed_2026","continuous"):
                r[name]=verify(market,data,c,*periods[name],curve=name=="continuous")
            r["test_delay"]=verify(market,data,c,*TEST,lag=1)
            r["test_high_fee"]=verify(market,data,c,*TEST,fee=.008)
            r["beats_btc_test"]=bool(r["test"]["final"]>btc["test"])
            print("FORMULA",family,c["seed"],"train",round(r["train"]["final"],2),"validation",round(r["validation"]["final"],2),
                  "test",round(r["test"]["final"],2),"2026",round(r["observed_2026"]["final"],2),"full",round(r["continuous"]["final"],2),flush=True)
        output.append({"family":family,"checked":checked,"locked":locked,"seconds":time.monotonic()-started})
        print("FAMILY",family,"screened",len(tr),"seconds",round(time.monotonic()-started,2),flush=True)
        # Persist after each family, without selecting on the test outcomes.
        SITE.mkdir(exist_ok=True)
        save_json(SITE/"formulas.json",{"version":"0.6","count":PER_FAMILY*len(output),"planned_count":PER_FAMILY*len(FAMILIES),
             "features":FEATURES,"families":output,"btc":btc,"market":meta,"news":nmeta,"elapsed_seconds":time.monotonic()-t,
             "methodology":"20k independent formulas per family; prior-close cross-sectional ranks; train 2023, validation 2024, locked test 2025 and observed 2026. 5% BTC target cap at rebalances, not a continuous hard cap; low correlation uses past absolute 30-day correlation; dynamic family excludes BTC. Screen approximates turnover from targets (no drift), exact verification includes minimum orders, fees, slippage. Missing long-history features are neutral; no prospective proof."})
        save_json(SITE/"formula-screen.json",{"count":len(all_rows),"rows":all_rows})
    if len(output)!=len(FAMILIES) or len(all_rows)!=PER_FAMILY*len(FAMILIES): raise RuntimeError("incomplete search")
    restore_progress(SITE,meta,nmeta)
    print("VERIFIED",len(all_rows),"scores",sum(len(f["locked"]) for f in output),"finalists; JSON round-trip passed",flush=True)
if __name__=="__main__": main()
