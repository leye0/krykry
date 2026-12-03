"""V1.0: train-only evolution of linear and interpretable nonlinear formula scores."""
import argparse,json,time
from collections import defaultdict
from pathlib import Path
from datetime import date
import numpy as np
from .settings import DATA
from .multiyear import merge_market,merge_news,TRADE_START
from .formulas import FAMILIES,PER_FAMILY,FEATURES,CADENCES,COUNTS,config,make_data,serial,save_json
from .phases import screen_all,exact_all,check_family
from .signals import ATOMS,HORIZONS,label
from .seeds import TRAIN,VALID,TEST,FEE,SLIP

VERSION="1.0"
FAMILIES_ACTIVE=tuple(f for f in FAMILIES if f!="low_correlation")
GENERATIONS=2
BATCH=5000
PARENTS=250
# 30% exploration, 50% mutation, 20% crossover per generation.
COUNTS_BY_OPERATOR=(1500,2500,1000)

def catalog(root,meta=None,nmeta=None):
    """Use only training statistics from V0.9 to propose interactions; no gate on their standalone success."""
    rules=[];seen=set()
    for h in HORIZONS:
        obj=json.loads((root/f"signal-{h}"/"signal-horizon.json").read_text())
        if obj["horizon"]!=h or (meta is not None and (obj["market"]!=meta or obj["news"]!=nmeta)):
            raise ValueError("wrong signal artifact")
        rows=sorted((r for r in obj["screen"] if len(r["rule"])>1),
                    key=lambda r:(-r["train"]["score"],r["rule"]))
        n=0
        for r in rows:
            key=tuple(r["rule"])
            if key not in seen:
                rules.append(key);seen.add(key);n+=1
                if n==6:break
        if n!=6:raise ValueError("not enough training interactions")
    return rules

def extend(data,rules):
    """Nonlinear features are binary conditions and AND interactions, known at the same decision time."""
    orig=data["matrix"];t,_,m=orig.shape
    matrix=np.empty((t,len(FEATURES)+len(ATOMS)+len(rules),m),dtype=np.float32)
    matrix[:,:len(FEATURES),:]=orig
    for k,(i,s,v) in enumerate(ATOMS):
        if i==len(FEATURES):
            x=data["breadth"][:,None]
            pred=x<=v if s<0 else x>=v
        else:pred=s*orig[:,i,:]>=v
        matrix[:,len(FEATURES)+k,:]=pred
    for k,rule in enumerate(rules):
        dst=matrix[:,len(FEATURES)+len(ATOMS)+k,:]
        dst.fill(1)
        for atom in rule:dst*=matrix[:,len(FEATURES)+atom,:]
    names=list(FEATURES)+[label(i) for i in range(len(ATOMS))]+[" AND ".join(label(i) for i in r) for r in rules]
    return {**data,"matrix":matrix},names

def pad(c,size):
    c=dict(c);v=np.asarray(c["weights"],np.float32)
    c["weights"]=np.pad(v,(0,size-len(v))).astype(np.float32)
    c["generation"]=0;c["operator"]="original";c["parents"]=[]
    return c

def norm(v):
    if not np.any(v):v[0]=1
    return (v/np.abs(v).sum()).astype(np.float32)

def fresh(family,rng,size):
    w=np.zeros(size,np.float32)
    inds=rng.choice(len(FEATURES),size=int(rng.integers(3,15)),replace=False)
    w[inds]=rng.normal(size=len(inds))
    if rng.random()<.75:
        ix=rng.choice(np.arange(len(FEATURES),size),size=int(rng.integers(1,5)),replace=False)
        w[ix]=rng.normal(size=len(ix))
    return {"family":family,"cadence":int(rng.choice(CADENCES,p=[.05,.45,.30,.20])),"n":int(rng.choice(COUNTS)),
            "weights":norm(w),"cuts":sorted(rng.uniform(.15,.8,2)),
            "exposure":sorted(rng.uniform(0,1,3)) if family=="dynamic_exposure" else [float(rng.uniform(.65,1))]*3,
            "corr_max":1.}

def diverse(ids,archive,scores,limit):
    """Train-only selection with round-robin coverage of cadence and target count."""
    groups=defaultdict(list)
    for i in sorted(ids,key=lambda i:(-scores[i]["score"],i)):
        c=archive[i];groups[(c["cadence"],c["n"])].append(i)
    out=[]
    while len(out)<limit and groups:
        for k in sorted(groups,key=lambda k:(-scores[groups[k][0]]["score"],k)):
            out.append(groups[k].pop(0))
            if not groups[k]:del groups[k]
            if len(out)==limit:break
    return out

def child(family,g,i,archive,pool,size):
    rng=np.random.default_rng(np.random.SeedSequence([101,FAMILIES.index(family),g,i]))
    if i<COUNTS_BY_OPERATOR[0]:
        c=fresh(family,rng,size);parents=[];op="explore"
    else:
        first=int(rng.choice(pool));a=archive[first]
        c={**a,"weights":a["weights"].copy(),"exposure":list(a["exposure"]),"cuts":list(a["cuts"])}
        parents=[first];op="mutate"
        if i>=sum(COUNTS_BY_OPERATOR[:2]):
            second=int(rng.choice([p for p in pool if p!=first]))
            b=archive[second];parents.append(second);op="cross"
            alpha=float(rng.uniform(.2,.8));c["weights"]=alpha*c["weights"]+(1-alpha)*b["weights"]
            c["exposure"]=[alpha*x+(1-alpha)*y for x,y in zip(c["exposure"],b["exposure"])]
            c["cuts"]=[alpha*x+(1-alpha)*y for x,y in zip(c["cuts"],b["cuts"])]
        w=c["weights"];active=w!=0
        w[active]*=1+rng.normal(0,.25,int(active.sum()))
        # Add a nonlinear bonus/penalty (soft, never hard-excludes a promising asset).
        ix=int(rng.integers(len(FEATURES),size))
        w[ix]+=float(rng.choice([-1,1])*rng.uniform(.05,.45))
        if rng.random()<.3:w[int(rng.integers(size))]+=rng.normal(0,.15)
        if rng.random()<.15:w[int(rng.choice(np.flatnonzero(w)))]=0
        c["weights"]=norm(w)
        if rng.random()<.15:c["cadence"]=int(rng.choice(CADENCES))
        if rng.random()<.15:c["n"]=int(rng.choice(COUNTS))
        if family=="dynamic_exposure":
            c["exposure"]=sorted(np.clip(np.array(c["exposure"])+rng.normal(0,.08,3),0,1))
            c["cuts"]=sorted(np.clip(np.array(c["cuts"])+rng.normal(0,.04,2),.05,.95))
        else:
            c["exposure"]=[float(np.clip(c["exposure"][0]+rng.normal(0,.06),.15,1))]*3
    c.update(seed=PER_FAMILY+(g-1)*BATCH+i,generation=g,operator=op,parents=parents)
    return c

def phase_metrics(market,data,c,periods):
    r={k:exact_all(market,data,c,*p) for k,p in periods.items()}
    r["test_delay"]=exact_all(market,data,c,*TEST,lag=1)
    r["test_high_fee"]=exact_all(market,data,c,*TEST,fee=.008)
    return r

def validate(obj,family,meta=None,nmeta=None):
    if obj["version"]!=VERSION or obj["family"]!=family or obj["new_count"]!=BATCH*GENERATIONS:raise ValueError("invalid experiment")
    if meta is not None and (obj["market"]!=meta or obj["news"]!=nmeta):raise ValueError("frozen input mismatch")
    if len(obj["generation_stats"])!=GENERATIONS or len(obj["screen"])!=BATCH*GENERATIONS or len(obj["locked"])!=12:raise ValueError("incomplete results")
    if [r["seed"] for r in obj["screen"]]!=list(range(PER_FAMILY,PER_FAMILY+BATCH*GENERATIONS)):raise ValueError("missing generated seed")
    for r in obj["locked"]:
        for name in ("train","validation","test","observed_2026","continuous","test_delay","test_high_fee"):
            if len(r[name]["phases"])!=r["config"]["cadence"]:raise ValueError("incomplete phases")
    return obj

def main():
    p=argparse.ArgumentParser();p.add_argument("family",choices=FAMILIES_ACTIVE);p.add_argument("--output",default="evolution-output/evolution-family.json")
    args=p.parse_args();family=args.family;path=Path(args.output);t=time.monotonic()
    market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    if path.exists():
        validate(json.loads(path.read_text()),family,meta,nmeta);print("RESUME",family,flush=True);return
    old=check_family(json.loads((Path("parents")/family/"phase-family.json").read_text()),family,meta,nmeta)
    rules=catalog(Path("signal-parents"),meta,nmeta)
    data,names=extend(make_data(market,news,end),rules);size=len(names)
    scores={r["seed"]:r["train"] for r in old["screen"]}
    archive={i:pad(config(family,i),size) for i in range(PER_FAMILY)}
    initial=diverse(list(archive),archive,scores,PARENTS)
    pool=initial;generation_stats=[];generated=[]
    for g in range(1,GENERATIONS+1):
        # Resume per completed generation from a single validated checkpoint.
        cp=path.parent/f"generation-{g}.json"
        if cp.exists():
            obj=json.loads(cp.read_text())
            if obj["family"]!=family or obj["market"]!=meta or obj["news"]!=nmeta or obj["pool"]!=pool or obj["features"]!=names or len(obj["rows"])!=BATCH:
                raise ValueError("generation checkpoint mismatch")
            rows=obj["rows"]
            for r in rows:
                c=r["config"];c["weights"]=np.asarray(c["weights"],np.float32)
                archive[c["seed"]]=c;scores[c["seed"]]=r["train"]
        else:
            batch=[child(family,g,i,archive,pool,size) for i in range(BATCH)]
            results=screen_all(data,batch,*TRAIN);rows=[]
            for c in batch:
                i=c["seed"];archive[i]=c;scores[i]=results[i]
                rows.append({"config":serial(c),"train":results[i]})
            cp.parent.mkdir(parents=True,exist_ok=True)
            save_json(cp,{"family":family,"market":meta,"news":nmeta,"pool":pool,"features":names,"rows":rows})
            assert len(json.loads(cp.read_text())["rows"])==BATCH
        ids=[r["config"]["seed"] for r in rows];generated+=ids
        generation_stats.append({"generation":g,"count":len(ids),"operators":{op:sum(archive[i]["operator"]==op for i in ids) for op in ("explore","mutate","cross")},
             "best_train_score":max(scores[i]["score"] for i in ids)})
        # All adaptation depends exclusively on training. Parents survive unchanged.
        pool=diverse(initial+generated,archive,scores,PARENTS)
        print("GENERATION",family,g,"count",len(ids),"best",generation_stats[-1]["best_train_score"],flush=True)
    # End evolution. Validation is opened only now, never fed into mutations.
    # Preserve quota for original and novel candidates as well as broad diversity.
    original_short=diverse(initial,archive,scores,64)
    novel_short=diverse(generated,archive,scores,192)
    shortlist=original_short+novel_short
    va=screen_all(data,[archive[i] for i in shortlist],*VALID)
    ranked=sorted(shortlist,key=lambda i:(-min(scores[i]["score"],va[i]["score"]),i))[:48]
    checked=[]
    for i in ranked:
        c=archive[i];x=exact_all(market,data,c,*TRAIN);y=exact_all(market,data,c,*VALID)
        checked.append({"config":serial(c),"train":x,"validation":y,"selection_score":min(x["score"],y["score"])})
    locked=sorted(checked,key=lambda r:(-r["selection_score"],r["config"]["seed"]))[:12]
    periods={"test":TEST,"observed_2026":(TEST[1],end),"continuous":(TRADE_START,end)}
    # A matched parent comparison is descriptive, never used to reselect.
    comparisons={}
    for r in locked:
        c=archive[r["config"]["seed"]];r.update(phase_metrics(market,data,c,periods))
        if c["parents"]:
            i=c["parents"][0]
            if i not in comparisons:comparisons[i]=phase_metrics(market,data,archive[i],periods)
            r["parent_comparison"]={"seed":i,"operator":archive[i]["operator"],
              "periods":{k:{v:comparisons[i][k][v] for v in ("median","worst","positive_fraction")} for k in periods}}
        print("EVOLUTION",family,c["seed"],c["operator"],"parents",c["parents"],"median",round(r["continuous"]["median"],2),
              "worst",round(r["continuous"]["worst"],2),"2025",round(r["test"]["median"],2),"2026",round(r["observed_2026"]["median"],2),flush=True)
    btc=old["btc"]
    result={"version":VERSION,"family":family,"market":meta,"news":nmeta,"features":names,"old_count":PER_FAMILY,"new_count":len(generated),
       "initial_parents":initial,"generation_stats":generation_stats,"screen":[{"seed":i,"operator":archive[i]["operator"],"parents":archive[i]["parents"],"train":scores[i],"validation":va.get(i)} for i in generated],
       "checked":checked,"locked":locked,"btc":btc,"seconds":time.monotonic()-t}
    save_json(path,result);validate(json.loads(path.read_text()),family,meta,nmeta)
    print("EVOLUTION VERIFIED",family,len(generated),"seconds",round(time.monotonic()-t,2),flush=True)
if __name__=="__main__":main()
