"""V0.3 exploratory execution and regime experiments; V0.2 remains unchanged."""
import json, math, statistics
from datetime import date, timedelta
from .settings import DATA,SITE,START,days
from .backtest import features, rankings

# Defined after observing V0.2. All results exploratory on this interval.
MODES = ("C00_cash","C01_matched_momentum","C02_matched_defensive",
         "C03_btc_trend","C04_market_breadth","C05_dual_gate",
         "C06_absolute_momentum","C07_btc_tactical","C08_news_gate",
         "C09_low_volatility","C10_pullback_trend","C11_liquid_gate")

def signal(market, f, d, mode, n):
    # Only closed bars strictly before d. Unknown trend means risk-off.
    btc=market.get("BTCUSDT",{})
    past=[(d-timedelta(days=i)).isoformat() for i in range(1,31)]
    known=all(k in btc for k in past)
    trend=known and btc[past[0]][1]>statistics.mean(btc[k][1] for k in past)
    breadth=sum(v["m30"]>0 for v in f.values())/len(f) if f else 0
    if mode=="C00_cash": return [],False
    if mode=="C07_btc_tactical": return (["BTCUSDT"] if trend else []),trend
    rank=rankings(f,"A09_defensive" if mode in ("C02_matched_defensive","C03_btc_trend","C04_market_breadth","C05_dual_gate") else "A05_hybrid" if mode=="C08_news_gate" else "A06_price_volume")
    if mode=="C09_low_volatility": rank=sorted(f,key=lambda s:(-f[s]["stability"],-f[s]["liquid"],s))
    if mode=="C11_liquid_gate": rank=list(f)
    if mode in ("C03_btc_trend","C05_dual_gate","C08_news_gate","C11_liquid_gate") and not trend: return [],False
    if mode in ("C04_market_breadth","C05_dual_gate") and breadth<.5: return [],False
    if mode=="C06_absolute_momentum":
        rank=[s for s in rank if f[s]["m30"]>0 and f[s]["m7"]>0]
    if mode=="C10_pullback_trend":
        rank=[s for s in rank if f[s]["m30"]>0 and f[s]["m7"]<0]
        rank.sort(key=lambda s:(-f[s]["m30"],f[s]["m7"],s))
    return rank[:n],True

def simulate(market, cache, mode, start, end, n=100, initial=1000,
             fee=.004, slip=.001, minimum=1., rotation=3, refill=10, lag=0):
    if n<1 or initial<=0 or not 0<=fee<1 or not 0<=slip<1 or minimum<=0 or rotation<1 or refill<1 or lag<0:
        raise ValueError("invalid config")
    if mode=="C07_btc_tactical": n=1
    holdings={}; marks={}; stale={}; cash=initial; curve=[]; tx=[]
    fees=slippage=turnover=0.; blocked=0; risk_days=0; paired=0; unpaired=0
    def value(s): return holdings[s]*marks[s] if stale.get(s,0)<=3 else 0.
    def equity(): return cash+sum(value(s) for s in holdings)
    def price(s,day):
        b=market.get(s,{}).get(day)
        return b[0] if b and b[0]>0 else None
    def sale(s,day):
        p=price(s,day)
        return holdings[s]*p*(1-slip) if p else 0.
    def sell(s,day,reason):
        nonlocal cash,fees,slippage,turnover,blocked
        v=sale(s,day)
        if v<minimum:
            blocked+=1; return False
        cost=v*fee; gross=v/(1-slip)
        cash+=v-cost; fees+=cost; slippage+=gross-v; turnover+=gross
        tx.append([day,s,"SELL",v,cost,reason]); del holdings[s]; return True
    def buy(s,day,budget,reason):
        nonlocal cash,fees,slippage,turnover
        p=price(s,day); v=min(cash,budget)/(1+fee)
        if not p or v<minimum or s in holdings: return False
        q=v/(p*(1+slip)); cost=v*fee
        holdings[s]=q; marks[s]=p; stale[s]=0
        cash=max(0.,cash-v-cost); fees+=cost; slippage+=v-q*p; turnover+=v
        tx.append([day,s,"BUY",v,cost,reason]); return True
    for day in days(start,end):
        d=date.fromisoformat(day)
        for s in holdings:
            p=price(s,day)
            if p: marks[s]=p; stale[s]=0
            else: stale[s]=stale.get(s,0)+1
        sd=d-timedelta(days=lag)
        target,on=signal(market,cache[sd.isoformat()],sd,mode,n)
        risk_days+=not on
        if d!=end:
            # On a risk-off day, exit every tradable holding. No rotation cap.
            # On an absolute filter contraction, exit excess positions; do not
            # substitute another asset merely to remain fully invested.
            if not on:
                for s in sorted(holdings): sell(s,day,"risk_off")
            else:
                target_set=set(target)
                outsiders=sorted(set(holdings)-target_set,key=lambda s:(value(s),s))
                excess=max(0,len(holdings)-len(target))
                for s in outsiders[:excess]: sell(s,day,"filter_exit")
                # Initial entry may fill all slots; subsequent refills capped.
                limit=n if d==start else refill
                filled=0
                for s in target:
                    if filled>=limit or len(holdings)>=len(target): break
                    if s in holdings: continue
                    if buy(s,day,equity()/n,"fill"): filled+=1
                # Match discretionary rotations; never sell solely to discover
                # replacement is below minimum. Preflight both at same open.
                outsiders=sorted(set(holdings)-target_set,key=lambda s:(value(s),s))
                candidates=[s for s in target if s not in holdings and price(s,day)]
                count=0
                for s in outsiders:
                    if count>=rotation or not candidates: break
                    v=sale(s,day)
                    if v<minimum: blocked+=1; continue
                    budget=min(equity()/n,cash+v*(1-fee))
                    if budget/(1+fee)<minimum: blocked+=1; continue
                    candidate=candidates.pop(0)
                    if sell(s,day,"rotation"):
                        if buy(candidate,day,budget,"rotation"): paired+=1; count+=1
                        else: unpaired+=1
        e=equity()
        curve.append({"date":day,"value":round(e,6),"cash":round(cash,6),"positions":len(holdings),"target_positions":len(target),"risk_on":on,
                      "dust_positions":sum(0<value(s)<minimum for s in holdings),"stale_positions":sum(stale.get(s,0)>0 for s in holdings)})
    vals=[p["value"] for p in curve]; peak=initial; dd=0.
    for v in vals: peak=max(v,peak); dd=min(dd,v/peak-1)
    rets=[b/a-1 for a,b in zip(vals,vals[1:]) if a>0]
    sd=statistics.stdev(rets) if len(rets)>1 else 0
    return {"strategy":mode,"fee_bps":round(fee*10000),"minimum":minimum,"target_positions":n,"lag":lag,
            "final":vals[-1],"return_pct":100*(vals[-1]/initial-1),"drawdown_pct":dd*100,"fees":fees,"slippage":slippage,
            "sharpe":statistics.mean(rets)/sd*math.sqrt(365) if sd else None,"trades":len(tx),"turnover":turnover,
            "paired_rotations":paired,"unpaired_rotations":unpaired,"blocked_orders":blocked,"risk_off_days":risk_days,
            "average_positions":statistics.mean(p["positions"] for p in curve),
            "average_cash_pct":100*statistics.mean(p["cash"]/p["value"] if p["value"]>0 else 0 for p in curve),
            "average_dust_positions":statistics.mean(p["dust_positions"] for p in curve),"curve":curve,"transactions":tx}

def main():
    baseline=json.loads((SITE/"results.json").read_text())
    market=json.loads((DATA/"market.json").read_text())
    news=json.loads((DATA/"news.json").read_text()) if (DATA/"news.json").exists() else {}
    end=date.fromisoformat(baseline["market"]["actual_end"])
    cache={d:features(market,date.fromisoformat(d),news) for d in days(START-timedelta(days=1),end)}
    results=[]
    for mode in MODES:
        if mode=="C08_news_gate" and not news: continue
        for fee in (.002,.004,.008):
            r=simulate(market,cache,mode,START,end,fee=fee)
            results.append(r)
            print("RISK",mode,fee,r["final"],r["average_positions"],r["average_cash_pct"],flush=True)
    robustness=[]
    for mode in MODES:
        if mode=="C08_news_gate" and not news: continue
        for n,minimum,lag in ((100,1,1),(100,5,0),(25,1,0)):
            r=simulate(market,cache,mode,START,end,n=n,minimum=minimum,lag=lag)
            robustness.append({k:v for k,v in r.items() if k not in ("curve","transactions")})
    diagnostics=[]
    for r in baseline["results"]:
        if r["fee_bps"]!=40: continue
        diagnostics.append({k:r[k] for k in ("strategy","final","fees","trades","average_positions","average_cash_pct","stale_impairments")})
    (SITE/"risk.json").write_text(json.dumps({"status":"exploratory_after_v02","currency":"USDT","market":baseline["market"],"results":results,"robustness":robustness,"baseline_diagnostics":diagnostics},allow_nan=False,separators=(",",":")))
if __name__=="__main__": main()
