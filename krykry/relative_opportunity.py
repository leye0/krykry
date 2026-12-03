"""Absolute-positive relative strength and changing BTC dependence, no BTC holdings."""
import json,time
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news
from .formulas import make_data,FEATURES,roll,lag,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .trend_positions import simulate,PHASES

def signals(close,btc):
    with np.errstate(divide="ignore",invalid="ignore"):
        lc=np.log(np.where(close>0,close,np.nan));r=lc-lag(lc,1)
        br=np.broadcast_to(r[:,btc:btc+1],r.shape)
        br=np.where(np.isfinite(r),br,np.nan)
        def moments(n):
            a,b=roll(r,n),roll(br,n)
            cov=roll(r*br,n)-a*b;vb=np.maximum(0,roll(br*br,n)-b*b);va=np.maximum(0,roll(r*r,n)-a*a)
            corr=np.divide(cov,np.sqrt(va*vb),out=np.full_like(cov,np.nan),where=va*vb>1e-16)
            beta=np.divide(cov,vb,out=np.full_like(cov,np.nan),where=vb>1e-12)
            return np.clip(corr,-1,1),beta
        c21,_=moments(21);c90,b90=moments(90)
        # Disjoint correlation windows: recent 21 days versus preceding 90.
        drop=lag(lag(c90,21)-c21,1)
        # Each daily residual uses beta estimated before that day's return.
        residual=r-lag(b90,1)*br
        a14=lag(roll(r,14)*14,1);a30=lag(roll(r,30)*30,1)
        rel14=lag(roll(r-br,14)*14,1);rel30=lag(roll(r-br,30)*30,1)
        res14=lag(roll(residual,14)*14,1)
        return {"a14":a14,"a30":a30,"rel14":rel14,"rel30":rel30,"res14":res14,"drop":drop,"past_corr":lag(lag(c90,21),1),"recent_corr":lag(c21,1)}

def candidates(z):
    # All thresholds are fixed before this experiment; not fitted to returns.
    a14,a30,r14,r30,res,drop,pc,rc=(z[k] for k in ("a14","a30","rel14","rel30","res14","drop","past_corr","recent_corr"))
    p5=np.log1p(.05);p10=np.log1p(.10);p15=np.log1p(.15)
    return {
      "absolute14":(a14>=p5,a14,a14),
      "relative14":((a14>=p5)&(r14>=p10),r14,r14),
      "relative30":((a30>=p10)&(r30>=p15),r30,r30),
      "residual14":((a14>=p5)&(res>=p10),res,res),
      "decorr14":((a14>=p5)&(r14>=p10)&(pc>=.5)&(drop>=.3),r14,r14),
      "decorr_strict":((a14>=p10)&(r14>=p15)&(pc>=.5)&(rc<=.3)&(drop>=.3),r14,r14),
    }

def regime_stats(curve,btc_open,btc_gate,start,end):
    v=np.array(curve);ret=np.diff(v)/np.maximum(v[:-1],1e-12)
    b=btc_open[start:end+1];br=np.diff(b)/b[:-1]
    bear=~btc_gate[start:end];valid=np.isfinite(br)&np.isfinite(ret)
    def compound(mask):return float(100*(np.prod(1+ret[mask])-1))
    corr=float(np.corrcoef(ret[valid],br[valid])[0,1]) if valid.sum()>2 and np.std(ret[valid])>0 else None
    beta=float(np.cov(ret[valid],br[valid],ddof=0)[0,1]/np.var(br[valid])) if valid.sum()>2 and np.var(br[valid])>0 else None
    return {"btc_off_return":compound(bear),"btc_on_return":compound(~bear),"btc_down_day_return":compound(valid&(br<0)),"btc_corr":corr,"btc_beta":beta,"positive_months":None}

def main():
    started=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    d=protect(make_data(market,news,end),"guard");op=d["open"];close=np.full_like(op,np.nan);forced=np.zeros(op.shape,bool);btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:close[d["di"][day],j]=v[1]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    eligible=d["eligible"].copy();eligible[:,btc]=False
    gs=gates(close);z=signals(close,btc);cs=candidates(z);periods=[];last=d["di"][str(end)]
    for first in (date(2023,5,1),date(2025,1,1)):
        rows=[]
        for name,(entry,score,relative) in cs.items():
            for local in ("ema5","ema20"):
                for exit_type in ("ema","relative"):
                    # Optional exit if the corresponding absolute/relative signal turns negative.
                    gate=gs[local] if exit_type=="ema" else gs[local]&np.isfinite(relative)&(relative>=0)
                    e=eligible&entry&np.isfinite(score)
                    assert not e[:,btc].any()
                    phases=[]
                    for phase in PHASES:
                        a=first+timedelta(days=phase);i=d["di"][str(a)]
                        args=(op,e,gate,score,forced,i,last,"active")
                        r=simulate(*args,stake_fraction=.1);stress=simulate(*args,stake_fraction=.1,fee=.008)
                        cv=r.pop("curve");r.pop("events");r.update(regime_stats(cv,op[:,btc],gs["asym5_2"][:,btc],i,last))
                        prev=1000.;r["annual"]={}
                        for y in range(a.year,end.year+1):
                            j=d["di"][str(date(y+1,1,1))] if y<end.year else last
                            r["annual"][str(y)]=100*(cv[j-i]/max(prev,1e-12)-1);prev=cv[j-i]
                        boundaries=[k for k in range(i+1,last+1) if d["dates"][k].endswith("-01")]+([last] if not d["dates"][last].endswith("-01") else [])
                        monthly=np.array([cv[k-i] for k in [i]+boundaries]);r["positive_months"]=float(100*np.mean(np.diff(monthly)>1e-9))
                        r["stress"]=stress["final"];r["phase"]=phase;phases.append(r)
                    row={"signal":name,"local":local,"exit":exit_type,"phases":phases,"worst":min(p["final"] for p in phases),"all_profitable":all(p["final"]>1000 for p in phases)}
                    for k in ("final","dd","fees","trades","exposure","positions","stress","btc_off_return","btc_on_return","btc_down_day_return","btc_corr","btc_beta","positive_months"):
                        v=[p[k] for p in phases if p[k] is not None];row[k]=float(np.median(v)) if v else None
                    row["annual"]={y:float(np.median([p["annual"][y] for p in phases])) for y in phases[0]["annual"]}
                    rows.append(row)
        rows.sort(key=lambda r:-r["final"]);periods.append({"start":str(first),"end":str(end),"rows":rows})
        print("RELATIVE SUMMARY",str(first),json.dumps({"count":len(rows),"profitable":sum(r["final"]>1000 for r in rows),"robust":sum(r["all_profitable"] and r["stress"]>1000 for r in rows),"top":[{k:v for k,v in r.items() if k!="phases"} for r in rows[:8]]}),flush=True)
    save_json(SITE/"relative-opportunity.json",{"periods":periods,"market":meta,"methodology":"24 fixed variants per period. BTC never held. No BTC market-wide trading gate. Positive absolute 14/30-day return required; relative return is log price ratio change; residual return uses trailing beta90 estimated before each return. Correlation drop compares recent 21 days to nonoverlapping preceding 90 days. Absolute-only controls. EMA65 ±5/20 exits, optional exit on corresponding strength below zero. All entry signals based on prior closes, current open execution, 10 slots with 10% equity per entry, no rebalance, cash allowed. 1M prior liquidity, partial delist ledger, 40bps fee + 10bps slippage each side, stress fee 80bps. May 1 2023 start permits beta/correlation warmup. BTC regime attribution compounds portfolio daily returns on BTC EMA65 +5/-2 off/on days; not standalone strategy returns. Correlation/beta measured retrospectively, overlapping regimes, no true holdout. Positive month share includes partial first/last periods. Cash benchmark 1000."})
    print("RELATIVE VERIFIED",len(periods)*len(rows),"comparisons",round(time.monotonic()-started,2),"seconds",flush=True)
if __name__=="__main__":main()
