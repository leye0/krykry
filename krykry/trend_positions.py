"""Event-driven trend positions: no target-weight rebalancing or forced rotation."""
import json,time
from datetime import date,timedelta
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market,merge_news
from .formulas import make_data,FEATURES,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .seeds import FEE,SLIP,MINIMUM
from .adaptive import execute

FILTERS=("ema5","asym5_2","ema10","ema20")
SELECTORS=("liquid","momentum30","lowvol","lowvol_mom","quiet_breakout","news_momentum","random")
MODES=("fresh","active")
PHASES=(0,3,6)

def simulate(op,eligible,gate,score,forced,start,end,mode,n=10,fee=FEE,trace=False,stake_fraction=None):
    """Current open execution; signal arrays already lagged. Fixed units until exit.
    Cap at entry only; winning positions may grow above 1/n. No synthetic sale on missing prices.
    """
    fraction=1/n if stake_fraction is None else stake_fraction
    if not 0<fraction<=1:raise ValueError('invalid entry stake')
    m=op.shape[1];cash=1000.;qty=np.zeros(m);marks=np.zeros(m);stale=np.zeros(m,dtype=int)
    pending=np.zeros(m,bool);basis=np.zeros(m);peak=1000.;dd=0.;fees=slip=turnover=0.
    buys=sells=winning=0;closed_pnl=0.;exposure=[];curve=[];counts=[];events=[];skipped=0
    for i in range(start,end+1):
        px=op[i];quoted=np.isfinite(px)&(px>0);held=qty>0
        marks[held&quoted]=px[held&quoted];stale[held&quoted]=0;stale[held&~quoted]+=1
        value=lambda:qty*np.where(stale<=3,marks,0.)
        if i<end:
            pending|=held&(~gate[i]|forced[i])
            for j in np.flatnonzero(held&pending&quoted):
                gross=qty[j]*px[j];proceeds=gross*(1-SLIP);cost=proceeds*fee
                if proceeds<MINIMUM:
                    skipped+=1;continue
                net=proceeds-cost;cash+=net;fees+=cost;slip+=gross-proceeds;turnover+=gross;sells+=1
                pnl=net-basis[j];closed_pnl+=pnl;winning+=int(pnl>0)
                if trace:events.append((i,int(j),"sell",float(qty[j]),float(net)))
                qty[j]=basis[j]=0.;pending[j]=False
            equity=cash+value().sum()
            if mode=="fresh":
                previous=gate[i-1] if i else np.zeros(m,bool)
                candidates=gate[i]&~previous
            else:
                candidates=gate[i]
            ok=eligible[i]&quoted&candidates&~forced[i]&(qty==0)&~held
            ids=np.flatnonzero(ok);ids=ids[np.lexsort((ids,-score[i,ids]))]
            slots=n-int(np.count_nonzero(qty))
            # Entry stake = 1/n of current marked equity, no renormalizing or selling winners.
            for j in ids[:max(0,slots)]:
                stake=min(equity/n if stake_fraction is None else equity*fraction,cash);gross=stake/(1+fee)
                if gross<MINIMUM:break
                cost=gross*fee;q=gross/(px[j]*(1+SLIP));cash-=gross+cost
                qty[j]=q;basis[j]=gross+cost;marks[j]=px[j];stale[j]=0
                fees+=cost;slip+=gross-q*px[j];turnover+=gross;buys+=1
                if trace:events.append((i,int(j),"buy",float(q),float(stake)))
        invested=float(value().sum());equity=cash+invested;peak=max(peak,equity);dd=max(dd,1-equity/peak)
        curve.append(float(equity));exposure.append(invested/equity if equity>0 else 0.);counts.append(int(np.count_nonzero(qty)))
        assert cash>=-1e-7 and np.count_nonzero(qty)<=n
    return {"final":float(equity),"dd":-100*dd,"fees":float(fees),"slippage":float(slip),"turnover":float(turnover),"trades":buys+sells,"buys":buys,"sells":sells,"win_trade_pct":100*winning/sells if sells else None,"closed_pnl":float(closed_pnl),"exposure":float(np.mean(exposure)),"positions":float(np.mean(counts)),"blocked_dust_sales":skipped,"unquoted_held":int(np.count_nonzero((qty>0)&~np.isfinite(op[end]))),"curve":curve,"events":events}

def main():
    started=time.monotonic();market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"]);news,nmeta=merge_news(DATA,end)
    d=protect(make_data(market,news,end),"guard");op=d["open"];close=np.full_like(op,np.nan);forced=np.zeros(op.shape,bool)
    for j,s in enumerate(d["symbols"]):
        for day,b in market[s].items():
            if day in d["di"]:close[d["di"][day],j]=b[1]
        if s in EVENTS:forced[d["di"][EVENTS[s]]:,j]=True
    gs=gates(close);f={n:d["matrix"][:,k,:] for k,n in enumerate(FEATURES)}
    scores={"liquid":f["liquidity"],"momentum30":f["momentum_30"],"lowvol":-f["vol30"],"lowvol_mom":f["momentum_90"]-f["vol30"],"quiet_breakout":f["momentum_3"]-f["vol90"]+f["volume7"],"news_momentum":f["news7"]+f["momentum_7"],"random":np.random.default_rng(65105).random(op.shape)}
    periods=[];last=d["di"][str(end)]
    for first in (date(2023,3,7),date(2025,1,1)):
        rows=[]
        for mode in MODES:
            for sel in SELECTORS:
                for gate in FILTERS:
                    phases=[]
                    for phase in PHASES:
                        a=first+timedelta(days=phase);i=d["di"][str(a)]
                        r=simulate(op,d["eligible"],gs[gate],scores[sel],forced,i,last,mode)
                        stress=simulate(op,d["eligible"],gs[gate],scores[sel],forced,i,last,mode,fee=.008)
                        cv=r.pop("curve");r.pop("events");prev=1000.;r["annual"]={}
                        for y in range(a.year,end.year+1):
                            j=d["di"][str(date(y+1,1,1))] if y<end.year else last
                            r["annual"][str(y)]=100*(cv[j-i]/max(prev,1e-12)-1);prev=cv[j-i]
                        r["stress"]=stress["final"];r["phase"]=phase;phases.append(r)
                    row={"mode":mode,"selector":sel,"gate":gate,"phases":phases,"worst":min(p["final"] for p in phases)}
                    for k in ("final","dd","fees","slippage","turnover","trades","buys","sells","exposure","positions","stress"):
                        row[k]=float(np.median([p[k] for p in phases]))
                    row["annual"]={y:float(np.median([p["annual"][y] for p in phases])) for y in phases[0]["annual"]}
                    rows.append(row)
        btc=d["btc"];i=d["di"][str(first)]
        bench={"hold":execute(market,{str(first):{"BTCUSDT":1.}},first,end,cadence=10000,curve=False)["final"],"cash":1000.}
        for gate in FILTERS:
            r=simulate(op[:,btc:btc+1],np.ones((len(op),1),bool),gs[gate][:,btc:btc+1],np.zeros((len(op),1)),np.zeros((len(op),1),bool),i,last,"active",n=1)
            bench[gate]=r["final"]
        rows.sort(key=lambda r:-r["final"])
        periods.append({"start":str(first),"end":str(end),"rows":rows,"btc":bench})
        print("POSITIONS SUMMARY",str(first),json.dumps({"count":len(rows),"profitable":sum(r["final"]>1000 for r in rows),"top":[{k:v for k,v in r.items() if k!="phases"} for r in rows[:10]],"btc":bench,"by_mode":{m:{"profitable":sum(r["final"]>1000 for r in rows if r["mode"]==m),"median":float(np.median([r["final"] for r in rows if r["mode"]==m]))} for m in MODES}}),flush=True)
    save_json(SITE/"trend-positions.json",{"periods":periods,"market":meta,"news":nmeta,"methodology":"56 named variants per period; fixed units until exit; no daily rebalancing or weekly rotation. Fresh = only false-to-true gate transitions, no initial active entry unless transition that day; active = any active gate when slot available. Max 10 simultaneous positions, entry stake 10% marked equity capped by cash; weights drift. Sales only on gate off or known delist announcement, pending if no quote; stale marks <=3 days then zero conservative. Dust cannot be sold below minimum. Fees 40bps + 10bps slippage per side; stress 80bps commission. Entry guard >=1M prior liquidity and partial delist ledger. Same data already explored, 3 start offsets, no optimization. BTC benchmarks single start, marked at final open, no forced liquidation."})
    print("POSITIONS VERIFIED",len(periods)*len(rows),"comparisons",round(time.monotonic()-started,2),"seconds",flush=True)
if __name__=="__main__":main()
