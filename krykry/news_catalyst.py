"""Independent news-attention sleeve, fixed hypotheses, stored archives only."""
import json,time,re
from datetime import date
from pathlib import Path
import numpy as np
from .settings import DATA,SITE
from .early_hybrid import load as load_early
from .multiyear import merge_market,merge_news
from .news import publication,normalize
from .formulas import make_data,save_json,lag,roll
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising,forward,stats
from .shock_hybrid import run,combine
from .hybrid_rolling import compact,metrics,summarize,paired
from .seeds import FEE,SLIP,MINIMUM

def articles(data,dates,symbols):
    """Dedup same normalized title per ticker/availability day and ID globally.
    Use tagged provider sentiment only; no retrospective LLM labels."""
    di={d:i for i,d in enumerate(dates)};si={s:i for i,s in enumerate(symbols)}
    shape=(len(dates),len(symbols));total=np.zeros(shape);positive=total.copy();negative=total.copy()
    seen=set();titles=set();coverage=np.zeros(len(dates),bool);firstseen=0;unique=0
    for d in dates:
        if d<"2023-01-01":continue
        root=data/"history"/"news"/d[:4]/"days"
        p=root/(d+".json")
        if not p.exists():p=data/"news-days"/(d+".json")
        if not p.exists():raise ValueError("missing validated archive "+d)
        rec=json.loads(p.read_text());assert rec["schema"]==1 and rec["date"]==d
        coverage[di[d]]=True
        for a in rec["items"]:
            if publication(a)!=d:continue
            ident=a.get("id") or a.get("url") or a.get("link") or a.get("title")
            if not ident or str(ident) in seen:continue
            seen.add(str(ident));unique+=1
            firstseen+=bool(a.get("first_seen") or a.get("firstSeen") or a.get("captured_at"))
            title=re.sub(r"[^\w]+"," ",str(a.get("title") or "").casefold()).strip()
            for dd,s,v in set(normalize(a)):
                if dd<d or dd not in di or s not in si:continue
                key=(dd,s,title)
                if title and key in titles:continue
                if title:titles.add(key)
                i,j=di[dd],si[s];total[i,j]+=1
                positive[i,j]+=v>0;negative[i,j]+=v<0
    return total,positive,negative,coverage,{"unique":unique,"with_first_seen":firstseen,"scored_tags":int(total.sum()),"covered_days":int(coverage.sum())}

def signals(total,pos,neg,coverage,eligible):
    """Date i uses only availability dates <= i-1; prior baseline excludes current news."""
    n=lag(total,1);p=lag(pos,1);b=lag(neg,1)
    avg=lag(roll(total,28),2)
    warm=lag(roll(coverage.astype(float)[:,None],29),1)[:,0]==1
    # Floor prevents one article on an otherwise silent asset from counting as a surge.
    surprise=n/np.maximum(avg,.5)
    common=eligible&warm[:,None]&(n>=2)&(surprise>=3)
    bullish=common&(p>=2)&(p>=2*n/3)&(b==0)
    return {"attention":(rising(common),surprise),
            "positive":(rising(bullish),surprise),
            "positive_strict":(rising(bullish&(n>=3)),surprise)}

def catalyst_engine(op,events,score,forced,btc,btc_gate,start,end,capital=1000.,mode="dynamic",fee=FEE,trace=False,horizon=3):
    """BTC priority in dynamic mode. No sale of a rebound to fund BTC.
    Fixed-mode sleeves are separate wallets. Entry stakes are 10% of wallet equity.
    Sell at the third subsequent open, or first executable open if missing/dust.
    """
    m=op.shape[1];cash=float(capital);qty=np.zeros(m);marks=np.zeros(m);stale=np.zeros(m,int)
    basis=np.zeros(m);due=np.full(m,-1,int);fees=slip=0.;pnl=np.zeros(m)
    buys=sells=alt_buys=alt_sells=missed=blocked=0;curves=[];weights=[];log=[]
    for i in range(start,end+1):
        px=op[i];quoted=np.isfinite(px)&(px>0);held=qty>0
        marks[held&quoted]=px[held&quoted];stale[held&quoted]=0;stale[held&~quoted]+=1
        def values():return qty*np.where(stale<=3,marks,0.)
        def sell(j):
            nonlocal cash,fees,slip,sells,alt_sells,blocked
            gross=qty[j]*px[j];proceeds=gross*(1-SLIP)
            if proceeds<MINIMUM:blocked+=1;return
            cost=proceeds*fee;net=proceeds-cost;cash+=net;fees+=cost;slip+=gross-proceeds
            pnl[j]+=net-basis[j];sells+=1;alt_sells+=int(j!=btc)
            if trace:log.append([i,int(j),"sell",float(net),int(due[j])])
            qty[j]=basis[j]=0.;due[j]=-1
        def buy(j,stake):
            nonlocal cash,fees,slip,buys,alt_buys
            stake=min(cash,stake);gross=stake/(1+fee)
            if gross<MINIMUM:return False
            q=gross/(px[j]*(1+SLIP));cost=gross*fee
            cash-=gross+cost;qty[j]+=q;basis[j]+=gross+cost
            marks[j]=px[j];stale[j]=0;fees+=cost;slip+=gross-q*px[j]
            buys+=1;alt_buys+=int(j!=btc)
            if j!=btc:due[j]=i+horizon
            if trace:log.append([i,int(j),"buy",float(stake),int(due[j])])
            return True
        sell_mask=held&((due>=0)&((due<=i)|forced[i]))
        sell_mask[btc]=i<end and held[btc] and not btc_gate[i]
        for j in np.flatnonzero(sell_mask&quoted):sell(j)
        if i<end:
            # BTC may absorb newly released cash; no daily target rebalancing.
            if mode in ("btc","dynamic") and btc_gate[i] and quoted[btc] and cash>=MINIMUM*(1+fee):
                if mode=="dynamic" or qty[btc]==0:buy(btc,cash)
            if mode in ("alt","dynamic") and i+horizon<=end:
                ok=events[i]&quoted&~forced[i]&(qty==0)&~held
                ok[btc]=False
                ids=np.flatnonzero(ok);ids=ids[np.lexsort((ids,-score[i,ids]))]
                slots=10-int(np.count_nonzero(qty)-int(qty[btc]>0))
                stake=(cash+values().sum())*.1
                for j in ids[:max(0,slots)]:
                    if not buy(j,stake):break
                missed+=int(np.count_nonzero(events[i])-sum(1 for j in ids if due[j]==i+horizon))
        v=values();eq=float(cash+v.sum());curves.append(eq)
        weights.append([v[btc]/eq if eq>0 else 0.,(v.sum()-v[btc])/eq if eq>0 else 0.])
        assert cash>=-1e-7 and np.count_nonzero(qty)-int(qty[btc]>0)<=10
    v=values();pnl+=v-basis
    assert abs(float(pnl.sum())-(curves[-1]-capital))<1e-6*max(1,capital)
    return {"curve":np.asarray(curves),"weights":np.array(weights),"fees":fees,"slippage":slip,"trades":buys+sells,"alt_buys":alt_buys,"alt_sells":alt_sells,"missed":missed,"blocked":blocked,"btc_pnl":float(pnl[btc]),"alt_pnl":float(pnl.sum()-pnl[btc]),"log":log}


def sleeve(args,gate,i,j,h,fee=FEE,capital=1000.):
    return catalyst_engine(*args,gate,i,j,capital=capital,mode="alt",fee=fee,horizon=h)

def corr(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if len(a)<3 or np.std(a)<1e-12 or np.std(b)<1e-12:return None
    return float(np.corrcoef(a,b)[0,1])

def dependence(c,base,btc,dates):
    r=np.diff(c)/np.maximum(c[:-1],1e-12);br=np.diff(base)/np.maximum(base[:-1],1e-12);rr=np.diff(btc)/btc[:-1]
    # Use common monthly boundaries; report only actual intervals in this run.
    inds=[0]+[i for i,d in enumerate(dates) if i>0 and d.endswith("-01")]
    if inds[-1]!=len(c)-1:inds.append(len(c)-1)
    a=np.array(c)[inds];b=np.array(base)[inds]
    ar=a[1:]/a[:-1]-1;bb=b[1:]/b[:-1]-1;bad=bb<0
    return {"daily_corr_hybrid":corr(r,br),"daily_corr_btc":corr(r,rr),"monthly_corr_hybrid":corr(ar,bb),
            "hybrid_negative_months":int(bad.sum()),"positive_when_hybrid_negative":int((bad&(ar>0)).sum()),
            "mean_when_hybrid_negative":float(100*ar[bad].mean()) if bad.any() else None,"active_days":int(np.sum(np.abs(r)>1e-10))}

def main():
    t=time.monotonic();market,sources=load_early(DATA);new,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    for s,bars in new.items():
        dest=market.setdefault(s,{})
        if dest.keys()&bars.keys():raise ValueError("overlap")
        dest.update(bars)
    assert sum(len(v) for v in market.values())==248517+meta["bars"]
    # Verify archive hashes through existing reader; scores intentionally unused.
    _,nm=merge_news(DATA,end)
    d=protect(make_data(market,{},end,first=date(2020,1,1)),"guard")
    op=d["open"];close=np.full_like(op,np.nan);volume=close.copy();forced=np.zeros(op.shape,bool);btc=d["btc"];dates=d["dates"];last=len(dates)-1
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            i=d["di"][day];close[i,j]=v[1];volume[i,j]=v[2]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    e=d["eligible"].copy();e[:,btc]=False;x=features(close,volume,e)
    events=rising(e&(x["a3"]<=np.log(.95))&(x["shock"]<=-2))&np.isfinite(op)&(op>0)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    first=d["di"]["2020-03-07"];events[:first]=False
    gate=gates(close)["asym5_2"][:,btc]
    base=compact(op,events,-x["shock"],forced,btc)
    assert abs(run(*base,gate,first,last,"dynamic")["curve"][-1]-14862.453480131544)<1e-5
    total,pos,neg,cov,ncounts=articles(DATA,dates,d["symbols"])
    print("CATALYST COVERAGE",json.dumps(ncounts),flush=True)
    cs=signals(total,pos,neg,cov,e&(d["liquidity"]>=20e6))
    start=d["di"]["2023-02-01"];quoted=np.isfinite(op)&(op>0);plans={};study=[]
    for name,(ev,score) in cs.items():
        ev=ev&quoted&~forced;ev[:start]=False
        for h in (3,7):
            key=name+str(h);plans[key]=(compact(op,ev,score,forced,btc),h)
            ret=forward(op,h)
            for cohort in ("all","2023","2024","2025","2026"):
                period=np.array([i>=start and i+h<=last and (cohort=="all" or day.startswith(cohort)) for i,day in enumerate(dates)])
                ii,jj=np.where(ev&period[:,None]);r=ret[ii,jj];good=np.isfinite(r)
                study.append({"name":key,"cohort":cohort,"n":len(r),"days":len(set(ii)),"missing":int((~good).sum()),"observed":stats(r),"zero_recovery":stats(np.where(good,r,-1.)),"day_weighted":stats([r[good&(ii==i)].mean() for i in np.unique(ii[good])])})
    print("CATALYST EVENTS",json.dumps(study),flush=True)
    # Cash sleeve comparator controls capital dilution. Separate wallets, no
    # leverage or daily rebalancing; each starts with its actual capital.
    def evaluate(i,j,fee=FEE,detail=False):
        original=run(*base,gate,i,j,"dynamic",fee=fee)
        bc=original["curve"]
        reduced=catalyst_engine(*base,gate,i,j,capital=800.,fee=fee)
        out={"dynamic":(bc,original),"hybrid80_cash20":(reduced["curve"]+200.,reduced)}
        for name,(args,h) in plans.items():
            solo=sleeve(args,gate,i,j,h,fee)
            little=sleeve(args,gate,i,j,h,fee,200.)
            out[name]=(solo["curve"],solo)
            out["mix_"+name]=(reduced["curve"]+little["curve"],combine(reduced,little))
        if not detail:return {k:metrics(v[0]) for k,v in out.items()}
        rows=[]
        for k,(cv,r) in out.items():
            final,dd=metrics(cv)
            rows.append({"name":k,"final":final,"dd":dd,"curve":cv.tolist(),"alt_buys":r["alt_buys"],"fees":r["fees"],"btc_weight":float(r["weights"][:,0].mean()),"alt_weight":float(r["weights"][:,1].mean()),**dependence(cv,bc,op[i:j+1,btc],dates[i:j+1])})
        return rows
    ranges=[("all",start,last)]+[(str(y),max(start,d["di"][str(y)+"-01-01"]),d["di"][str(y+1)+"-01-01"] if y<2026 else last) for y in range(2023,2027)]
    periods=[]
    for label,i,j in ranges:
        rows=evaluate(i,j,detail=True);stress=evaluate(i,j,.008)
        for r in rows:r["stress"]=stress[r["name"]][0]
        periods.append({"label":label,"start":dates[i],"end":dates[j],"rows":rows})
        print("CATALYST PORTFOLIO",label,json.dumps([{k:v for k,v in r.items() if k!="curve"} for r in rows]),flush=True)
    horizons=[]
    for h in (90,365):
        windows=[]
        for i in range(start,last-h+1,7):
            vals=evaluate(i,i+h);windows.append({"start":dates[i],"end":dates[i+h],"values":{k:list(v) for k,v in vals.items()}})
        cohorts={}
        for label in ("all","2023-24","2025-26"):
            rr=[r for r in windows if label=="all" or (r["end"]<"2025-01-01" if label=="2023-24" else r["start"]>="2025-01-01")]
            if not rr:continue
            vals={k:[r["values"][k] for r in rr] for k in rr[0]["values"]}
            cohorts[label]={"n":len(rr),"stats":{k:summarize(v) for k,v in vals.items()},"pairs":{k:paired(vals[k],vals["dynamic"]) for k in vals if k!="dynamic"}}
            print("CATALYST ROLLING",h,label,json.dumps(cohorts[label]),flush=True)
        horizons.append({"horizon":h,"cohorts":cohorts,"windows":windows})
    save_json(SITE/"news-catalyst.json",{"periods":periods,"horizons":horizons,"event_study":study,"coverage":ncounts,"news":nm,"sources":sources+meta["sources"],"methodology":"Third sleeve research only. Original hybrid preserved; 2020-26 exact final 14862.45348 asserted. News comparison 2023-02-01 to 2026-12-02 only; earlier partial archive excluded. Hash-validated cached archives; dedup by ID and normalized title/ticker/availability date. Tagged provider sentiment (no hindsight LLM), availability=max publication and first seen if provided; next UTC opening, first seen unverified, missing timestamps and 100 article cap limit historical validity. Prior 28-day attention baseline excludes signal day. 2+ tagged articles, >=3x usual activity with floor 0.5/day; positive version requires >=2/3 positive, at least two positive and no negative; strict >=3 articles. Fresh crossings only, prior liquidity >=20M, same guard, no BTC or price-direction filter for catalyst. Fixed 3 or 7 day holding; 10% initial equity per position, ten max, original execution and missing quote conventions. Fees 0.4% per side, stress 0.8%, slippage 0.1%. Solo and separate fixed-start 80% original hybrid/20% catalyst wallets versus original and 80% hybrid/20% cash. No rebalancing; actual 800/200 USDT sizes and minimum order. Monthly and daily correlation, negative-hybrid-month participation; inactivity can mechanically lower correlation. 90/365 day weekly starts, overlapping and retrospective; no independent validation. No provider downloads."})
    print("CATALYST VERIFIED",len(periods),"periods",sum(len(r["windows"]) for r in horizons),"windows",round(time.monotonic()-t,2),"seconds",flush=True)
if __name__=="__main__":main()
