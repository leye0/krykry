"""Long-only daily ranking. Signals as of prior close; trades at today's open."""
import json, math, statistics
from datetime import date,timedelta
from .settings import DATA,SITE,START,END,days

STRATEGIES=["A01_hold_liquid","BTC","A02_momentum7","A03_momentum30","A06_price_volume","A04_news","A05_hybrid","A07_regime"]
def features(market,d,news):
    prev=[(d-timedelta(days=i)).isoformat() for i in range(1,32)]
    f={}
    for s,b in market.items():
        if not all(k in b for k in prev): continue
        vol=statistics.median(b[k][2] for k in prev[:30])
        if vol<100000: continue
        c=b[prev[0]][1]
        f[s]={"liquid":vol,"m7":c/b[prev[7]][1]-1,"m30":c/b[prev[30]][1]-1,
              "volume":b[prev[0]][2]/vol,"news":news.get(prev[0],{}).get(s,0)}
    return dict(sorted(f.items(),key=lambda a:(-a[1]["liquid"],a[0]))[:500])

def rankings(f,mode):
    if mode=="BTC": return ["BTCUSDT"]
    if mode=="A01_hold_liquid": return list(f)
    keys=["m7","m30","volume","news"]
    ranks={}
    for k in keys:
        # Average rank for ties: unmentioned news stays neutral.
        seq=sorted(f,key=lambda s:f[s][k]); i=0
        while i<len(seq):
            j=i+1
            while j<len(seq) and f[seq[j]][k]==f[seq[i]][k]: j+=1
            for s in seq[i:j]: ranks.setdefault(s,{})[k]=(i+j-1)/2/max(1,len(seq)-1)
            i=j
    weights={"A02_momentum7":(1,0,0,0),"A03_momentum30":(0,1,0,0),
             "A06_price_volume":(.4,.4,.2,0),"A04_news":(0,0,0,1),
             "A05_hybrid":(.35,.35,.1,.2),"A07_regime":(.4,.4,.2,0)}[mode]
    return sorted(f,key=lambda s:(-sum(ranks[s][k]*w for k,w in zip(keys,weights)), -f[s]["liquid"],s))

def simulate(market,news,mode,start,end,fee=.004,slip=.001,n=100,initial=1000):
    cash=initial; holdings={}; marks={}; stale={}; fees=0.; slippage=0.; trades=0; turnover=0.; curve=[]; log=[]; impairments=0
    fixed=mode in ("BTC","A01_hold_liquid")
    n=1 if mode=="BTC" else n
    for day in days(start,end):
        d=date.fromisoformat(day)
        for s in list(holdings):
            bar=market[s].get(day)
            if bar:
                marks[s]=bar[0]; stale[s]=0
            else:
                stale[s]=stale.get(s,0)+1
                if stale[s]==4: impairments+=1
        def mark(s): return marks[s] if stale.get(s,0)<=3 else 0.
        def equity(): return cash+sum(q*mark(s) for s,q in holdings.items())
        def sell(s):
            nonlocal cash,fees,slippage,trades,turnover
            bar=market[s].get(day)
            if not bar: return False
            gross=holdings[s]*bar[0]
            if gross*(1-slip)<1: return False
            val=gross*(1-slip); cost=val*fee
            cash+=val-cost; fees+=cost; slippage+=gross-val; turnover+=gross; trades+=1
            log.append([day,s,"SELL",round(val,6),round(cost,6)])
            del holdings[s]; return True
        def buy(s,budget):
            nonlocal cash,fees,slippage,trades,turnover
            bar=market.get(s,{}).get(day)
            if not bar: return False
            val=min(cash,budget)/(1+fee)
            if val<1: return False
            px=bar[0]*(1+slip); qty=val/px; cost=val*fee
            cash-=val+cost; holdings[s]=qty; marks[s]=bar[0]; stale[s]=0
            fees+=cost; slippage+=val-qty*bar[0]; turnover+=val; trades+=1
            log.append([day,s,"BUY",round(val,6),round(cost,6)])
            return True
        # No rebalance at terminal mark; no final day's future information.
        if d!=end and (not fixed or d==start):
            f=features(market,d,news)
            rank=rankings(f,mode)
            target=rank[:n]
            risk_off=mode=="A07_regime" and f.get("BTCUSDT",{}).get("m30",0)<0
            if risk_off: target=target[:n//2]
            if d==start:
                budget=equity()/n
                for s in target: buy(s,budget)
            else:
                order={s:i for i,s in enumerate(rank)}
                losers=sorted(set(holdings)-set(target),key=lambda s:(-order.get(s,9999),s))
                for s in losers[:3]: sell(s)
                slots=max(0,len(target)-len(holdings))
                budget=min(equity()/n,cash/max(1,min(3,slots)))
                for s in [s for s in target if s not in holdings][:min(3,slots)]:
                    buy(s,budget)
        curve.append({"date":day,"value":round(equity(),6),"cash":round(cash,6),"positions":len(holdings)})
    peak=initial; dd=0.; rets=[]
    last=initial
    for p in curve:
        v=p["value"]; peak=max(peak,v); dd=min(dd,v/peak-1)
        if last>0: rets.append(v/last-1)
        last=v
    sd=statistics.stdev(rets) if len(rets)>1 else 0.
    return {"strategy":mode,"fee_bps":round(fee*10000),"final":last,"return_pct":(last/initial-1)*100,
            "drawdown_pct":dd*100,"sharpe_zero_rf":statistics.mean(rets)/sd*math.sqrt(365) if sd else None,
            "fees":round(fees,6),"slippage":round(slippage,6),"trades":trades,"turnover":round(turnover,6),
            "stale_impairments":impairments,"curve":curve,"transactions":log,
            "holdings":[{"symbol":s,"value":round(q*marks[s],6) if stale.get(s,0)<=3 else 0.} for s,q in sorted(holdings.items())]}
def main():
    market=json.loads((DATA/"market.json").read_text()); meta=json.loads((DATA/"market-meta.json").read_text())
    news=json.loads((DATA/"news.json").read_text()) if (DATA/"news.json").exists() else {}
    nm=json.loads((DATA/"news-meta.json").read_text()) if (DATA/"news-meta.json").exists() else {}
    end=date.fromisoformat(meta["actual_end"])
    modes=[s for s in STRATEGIES if news or s not in ("A04_news","A05_hybrid")]
    results=[]
    for mode in modes:
        for fee in (.002,.004,.008):
            results.append(simulate(market,news,mode,START,end,fee=fee))
            print(mode,fee,results[-1]["final"],flush=True)
    SITE.mkdir(exist_ok=True)
    (SITE/"results.json").write_text(json.dumps({"version":"0.1","capital":1000,"currency":"USDT","market":meta,"news":nm,"results":results},allow_nan=False,separators=(",",":")))
if __name__=="__main__": main()
