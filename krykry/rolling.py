"""V1.2: re-screen an unselected formula universe at every rolling decision."""
import argparse,json,time
from pathlib import Path
from datetime import date,timedelta
from collections import defaultdict,Counter
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news
from .formulas import FEATURES,FAMILIES,config,make_data,target_one,end_marks,save_json
from .evolution import extend,pad,fresh,FAMILIES_ACTIVE
from .signals import ATOMS,COST
from .adaptive import classify,execute,summarize,START,HISTORY,WINDOWS,CADENCE
from .seeds import FEE,period_dates

VERSION="1.2"
PER=5000
def rule_catalog():
    rng=np.random.default_rng(12001);rules=set()
    while len(rules)<30:
        r=tuple(sorted(map(int,rng.choice(len(ATOMS),2,replace=False))))
        if ATOMS[r[0]][0]!=ATOMS[r[1]][0]:rules.add(r)
    return sorted(rules)

def candidates(family,size):
    rng=np.random.default_rng(np.random.SeedSequence([12002,FAMILIES.index(family)]))
    out=[]
    for seed in sorted(rng.choice(20000,PER//2,replace=False)):
        c=pad(config(family,int(seed)),size);c["cadence"]=7;out.append(c)
    for j in range(PER//2):
        c=fresh(family,rng,size);c.update(seed=30000+j,cadence=7,operator="fresh")
        out.append(c)
    return out

def screen(data,cfg,lo,hi):
    """One independent seven-day round trip per entry day, conservative costs.
    Result indexed by entry day; exits are exactly seven days later."""
    op=data["open"];m=op.shape[1];result=np.empty((hi-lo+1,len(cfg)),np.float32)
    groups=defaultdict(list)
    for k,c in enumerate(cfg):groups[(c["family"],c["n"])].append(k)
    # Reuse the same entry/exit returns for every candidate and all windows.
    ret=np.array([np.divide(end_marks(op,i+7),op[i],out=np.zeros(m),where=np.isfinite(op[i])&(op[i]>0))*COST-1 for i in range(lo,hi+1)])
    for (family,n),ids in groups.items():
        for begin in range(0,len(ids),256):
            idx=ids[begin:begin+256];batch=[cfg[k] for k in idx];k=len(batch)
            w=np.stack([c["weights"] for c in batch]);cuts=np.array([c["cuts"] for c in batch]);ex=np.array([c["exposure"] for c in batch]);rr=np.arange(k)
            for t,i in enumerate(range(lo,hi+1)):
                ok=data["eligible"][i]&np.isfinite(op[i])&(op[i]>0)
                if family in ("no_btc","dynamic_exposure"):ok=ok.copy();ok[data["btc"]]=False
                score=(w@data["matrix"][i]).astype(np.float64)-np.arange(m)*1e-12
                score[:,~ok]=-np.inf
                picks=np.argpartition(score,m-n,axis=1)[:,m-n:]
                regime=(data["breadth"][i]>=cuts[:,0]).astype(int)+(data["breadth"][i]>=cuts[:,1]).astype(int)
                weights=np.broadcast_to((ex[rr,regime]/n)[:,None],picks.shape).copy()*ok[picks]
                if family=="btc_cap5":weights=np.where(picks==data["btc"],np.minimum(weights,.05),weights)
                result[t,idx]=np.log(np.maximum(1e-9,1+np.sum(weights*ret[t,picks],axis=1)))
        print("SCREEN",family,n,len(ids),flush=True)
    if not np.isfinite(result).all():raise ValueError("nonfinite screen")
    return result

def load():
    market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    data,names=extend(make_data(market,news,end),rule_catalog())
    return market,meta,nmeta,end,data,names

def family_job(family):
    t=time.monotonic();market,meta,nmeta,end,data,names=load()
    root=Path("rolling-output");root.mkdir(exist_ok=True)
    cfg=candidates(family,len(names));lo=data["di"][str(HISTORY)];hi=data["di"][str(end)]-7
    p=root/"returns.npy";q=root/"meta.json"
    if p.exists() and q.exists():
        x=json.loads(q.read_text())
        if x["market"]!=meta or x["news"]!=nmeta or x["family"]!=family or x["features"]!=names or x["version"]!=VERSION or x["ids"]!=[c["seed"] for c in cfg] or np.load(p,mmap_mode="r").shape!=(hi-lo+1,PER):raise ValueError("checkpoint mismatch")
        print("RESUME",family,flush=True);return
    x=screen(data,cfg,lo,hi)
    tmp=root/"tmp.npy";np.save(tmp,x);tmp.replace(p)
    save_json(q,{"version":VERSION,"family":family,"market":meta,"news":nmeta,"features":names,"lo":lo,"hi":hi,"ids":[c["seed"] for c in cfg]})
    print("FAMILY VERIFIED",family,x.shape,"seconds",round(time.monotonic()-t,2),flush=True)

class Prefix:
    def __init__(self,x,indices):
        self.indices=np.asarray(indices)
        self.sum=np.vstack([np.zeros((1,x.shape[1]),np.float64),np.cumsum(x[self.indices],axis=0,dtype=np.float64)])
    def query(self,lo,hi):
        a,b=np.searchsorted(self.indices,[lo,hi])
        return self.sum[b]-self.sum[a],int(b-a)

class Ranker:
    def __init__(self,x,states):
        self.x=x;self.states=states
        self.phases=[Prefix(x,np.arange(p,len(x),7)) for p in range(7)]
        self.regimes={s:Prefix(x,np.flatnonzero(states[:len(x)]==s)) for s in np.unique(states[:len(x)])}
    def score(self,i,window,mode):
        # i is decision day relative to HISTORY; only exits strictly before i.
        lo=max(0,i-window);hi=min(len(self.x),i-7)
        if hi<=lo:raise ValueError("no completed labels")
        rows=[]
        for p in self.phases:
            v,n=p.query(lo,hi)
            if n<2:raise ValueError("insufficient phase observations")
            rows.append(v/n)
        a=np.stack(rows);score=.7*a.mean(axis=0)+.3*a.min(axis=0)
        if mode=="regime" and self.states[i] in self.regimes:
            v,n=self.regimes[self.states[i]].query(lo,hi)
            if n>=7:
                alpha=n/(n+28.)
                score=(1-alpha)*score+alpha*v/n
        return score

def select(score,k,cash=True):
    # Stable tie-break; cash is represented by fewer than k selected slots.
    order=np.lexsort((np.arange(len(score)),-score))[:k]
    return [int(i) for i in order if not cash or score[i]>0]

def blend(data,cfg,indices,i,k):
    out=defaultdict(float)
    for j in indices:
        c=cfg[j];target={"BTCUSDT":1.} if c is None else target_one(data,i,c)
        for s,w in target.items():out[s]+=w/k
    return dict(sorted(out.items(),key=lambda x:(-x[1],x[0]))[:100])

def combine():
    t=time.monotonic();market,meta,nmeta,end,data,names=load()
    root=Path("rolling-artifacts");cfg=[];arr=[]
    lo=data["di"][str(HISTORY)];hi=data["di"][str(end)]-7
    for family in FAMILIES_ACTIVE:
        r=root/("rolling-"+family);x=json.loads((r/"meta.json").read_text());c=candidates(family,len(names))
        if x["version"]!=VERSION or x["family"]!=family or x["market"]!=meta or x["news"]!=nmeta or x["features"]!=names or x["ids"]!=[z["seed"] for z in c] or (x["lo"],x["hi"])!=(lo,hi):raise ValueError("invalid family artifact")
        a=np.load(r/"returns.npy")
        if a.shape!=(hi-lo+1,PER) or not np.isfinite(a).all():raise ValueError("invalid return matrix")
        cfg+=c;arr.append(a)
    op=data["open"][:,data["btc"]]
    btc=np.log(op[lo+7:hi+8]/op[lo:hi+1]*COST).astype(np.float32)
    matrix=np.column_stack([*arr,btc]);del arr
    cfg.append(None)
    close=np.asarray([market["BTCUSDT"].get(d,[np.nan,np.nan,0])[1] for d in data["dates"]])
    states=classify(close,data["breadth"])[lo:]
    ranker=Ranker(matrix,states)
    policies=[(mode,w,k,cash) for w in WINDOWS for mode,k,cash in (("global",1,True),("global",5,True),("regime",5,True),("global",5,False))]
    selections={}
    # Re-screen the entire broad library at each decision; cache only rankings, not future results.
    for i in range(data["di"][str(START)],data["di"][str(end)]):
        j=i-lo
        for w in WINDOWS:
            g=ranker.score(j,w,"global");r=ranker.score(j,w,"regime")
            selections[i,w]={"global1":select(g,1),"global5":select(g,5),"regime5":select(r,5),"forced5":select(g,5,False)}
        if (i-data["di"][str(START)])%100==0:print("RANKED",data["dates"][i],flush=True)
    phases=[]
    for phase in range(7):
        a=START+timedelta(days=phase);dates=period_dates(a,end,7)[:-1];ids=[data["di"][d] for d in dates];rows={}
        def run(name,chosen,k,fee=FEE):
            baskets={d:blend(data,cfg,ix,i,k) for d,i,ix in zip(dates,ids,chosen)}
            rr=execute(market,baskets,a,end,fee=fee)
            r=summarize(rr,a,end,[("BTC" if cfg[j] is None else cfg[j]["family"]+":"+str(cfg[j]["seed"])) for ix in chosen for j in ix])
            r["active_slots"]=sum(len(x) for x in chosen)/(k*len(chosen))
            r["unique_choices"]=len({j for x in chosen for j in x})
            rows[name]=r
        fixed=selections[ids[0],365]["global5"]
        run("fixed365",[fixed]*len(ids),5)
        run("cash",[[]]*len(ids),1)
        rows["btc_hold"]=summarize(execute(market,{str(a):{"BTCUSDT":1.}},a,end,cadence=10000),a,end,["BTC"])
        for mode,w,k,cash in policies:
            key="forced5" if not cash else mode+str(k)
            name=key+"_"+str(w);chosen=[selections[i,w][key] for i in ids]
            run(name,chosen,k)
            run(name+"_fee80",chosen,k,.008)
        phases.append({"phase":phase,"rows":rows})
        print("PHASE VERIFIED",phase,len(rows),flush=True)
    result=[]
    for name in sorted(phases[0]["rows"]):
        rr=[p["rows"][name] for p in phases];v=np.array([r["final"] for r in rr])
        result.append({"name":name,"median":float(np.median(v)),"worst":float(v.min()),"best":float(v.max()),"positive_fraction":float(np.mean(v>1000)),
          "median_drawdown":float(np.median([r["drawdown_pct"] for r in rr])),"median_2025":float(np.median([r["2025_return_pct"] for r in rr])),
          "median_2026":float(np.median([r["2026_return_pct"] for r in rr])),"median_fees":float(np.median([r["fees"] for r in rr])),
          "active_slots":float(np.mean([r.get("active_slots",1.) for r in rr])),
          "unique_choices":float(np.median([r.get("unique_choices",1) for r in rr])),
          "phases":[{"phase":i,"final":r["final"],"drawdown_pct":r["drawdown_pct"]} for i,r in enumerate(rr)]})
    old=json.loads((SITE/"adaptive.json").read_text())
    if old["market"]!=meta or old["news"]!=nmeta:raise ValueError("old benchmark mismatch")
    by={r["name"]:r for r in result}
    for r in result:
        name=r["name"];r["gain_fixed"]=float(np.median([x["final"]-y["final"] for x,y in zip(r["phases"],by["fixed365"]["phases"])]))
        if name.startswith("regime5"):
            other=by[name.replace("regime5","global5",1)]
            r["gain_regime"]=float(np.median([x["final"]-y["final"] for x,y in zip(r["phases"],other["phases"])]))
        print("ROLLING",name,"median",round(r["median"],2),"worst",round(r["worst"],2),"2025",round(r["median_2025"],2),"2026",round(r["median_2026"],2),"active",round(r["active_slots"],3),"dd",round(r["median_drawdown"],2),flush=True)
    out={"version":VERSION,"market":meta,"news":nmeta,"count":len(cfg)-1,"windows":WINDOWS,"rows":result,"previous":old["rows"],"seconds":time.monotonic()-t,
         "methodology":"20,000 candidates fixed without return-based preselection (2,500 original seeds and 2,500 fresh per family), 30 deterministic random interaction features. Weekly label net of full roundtrip cost, all seven entry phases, missing exits use shared 3-day stale mark. Rolling score uses mean and worst phase average log return, optional shrunk same-regime mean. Strictly completed labels before decision; 30/60/90/180/365 days. Top one or equal mix of five, cash for nonpositive slots, forced-five control. Exact continuous execution with shared engine, 7 phases and fee stress. Fixed365 chosen once from same pool; no annual reset. Search scores approximate independent trades, not actual equity. All evaluation history already explored; no prospective evidence."}
    save_json(SITE/"rolling.json",out)
    assert len(json.loads((SITE/"rolling.json").read_text())["rows"])==43
    print("ROLLING VERIFIED",len(cfg)-1,len(result),"policies",7,"phases","seconds",round(time.monotonic()-t,2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=(*FAMILIES_ACTIVE,"combine"));a=p.parse_args()
    combine() if a.mode=="combine" else family_job(a.mode)
