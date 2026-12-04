"""One-year hypothetical isolated-margin long-only sensitivity, no real trading."""
import json,math,time,csv,zipfile
from datetime import date,datetime,timezone,timedelta
from pathlib import Path
import numpy as np
from .settings import DATA,SITE
from .multiyear import merge_market
from .formulas import make_data,save_json
from .defensive import protect,EVENTS
from .trend_combo import gates
from .shock_diagnostics import features
from .signal_events import rising
from .shock_hybrid import run
from .seeds import MINIMUM
from .hybrid_rolling import metrics
START=date(2025,12,2)
END=date(2026,12,2)
LEVELS=(1.,1.25,1.5,2.,3.,5.,10.)
def load_lows(root,market,dates,symbols):
    # Reuse raw archives if present; never fetch historical prices again.
    low=np.full((len(dates),len(symbols)),np.nan);di={d:i for i,d in enumerate(dates)};si={s:j for j,s in enumerate(symbols)}
    count=0
    for p in (root/"market-blobs").glob("*.zip"):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                s=n.split("/")[-1].split("-1d-")[0]
                if s not in si or "-1d-" not in n:continue
                with z.open(n) as stream:
                    for raw in stream:
                        r=raw.decode("utf-8-sig").strip().split(",")
                        if len(r)<8 or not r[0].isdigit():continue
                        ts=int(r[0]);d=datetime.fromtimestamp(ts/(1e6 if ts>1e14 else 1e3),timezone.utc).date().isoformat()
                        if d not in di or d not in market[s]:continue
                        op,cl,lo=float(r[1]),float(r[4]),float(r[3]);old=market[s][d]
                        if not math.isclose(op,old[0],rel_tol=1e-10) or not math.isclose(cl,old[1],rel_tol=1e-10):raise ValueError("cached raw mismatch "+s+" "+d)
                        if not 0<lo<=min(op,cl):raise ValueError("invalid low")
                        low[di[d],si[s]]=lo;count+=1
    print("CACHED LOWS",count,"unique",int(np.isfinite(low).sum()),flush=True)
    return low
def simulate(op,close,low,events,score,forced,btc,gate,start,end,leverage=1.,fee=.002,slip=.001,annual=.10,maintenance=.05,mode="both",capital=1000.):
    """Isolated debt per asset, fixed exposure at entry; no daily leverage reset.
    Borrowed principal = collateral*(L-1). Interest compounds daily on debt.
    Liquidation wipes isolated margin; daily OHLC cannot reproduce execution.
    """
    m=op.shape[1];cash=float(capital);qty=np.zeros(m);debt=np.zeros(m);marks=np.zeros(m);stale=np.zeros(m,int);due=np.full(m,-1,int)
    fees=financing=slippage=0.;liquidations=[];curve=[];trade_count=alt_buys=0;missing_low=checked_low=0;max_notional=0.;min_buffer=None
    for i in range(start,end+1):
        px=op[i];quoted=np.isfinite(px)&(px>0);held=qty>0
        marks[held&quoted]=px[held&quoted];stale[held&quoted]=0;stale[held&~quoted]+=1
        def value():
            gross=qty*np.where(stale<=3,marks,0.)
            return np.maximum(0.,gross-debt)
        def liquidate(j,price,where):
            liquidations.append({"i":i,"asset":int(j),"where":where,"price":float(price),"debt":float(debt[j]),"qty":float(qty[j])})
            qty[j]=debt[j]=0.;due[j]=-1
        def threshold(j):return debt[j]/(qty[j]*(1-maintenance))
        for j in np.flatnonzero(held&quoted&(debt>0)):
            if px[j]<=threshold(j):liquidate(j,px[j],"open")
        def sell(j):
            nonlocal cash,fees,slippage,trade_count
            gross=qty[j]*px[j];proceeds=gross*(1-slip)
            if proceeds<MINIMUM:return
            cost=proceeds*fee;net=proceeds-cost-debt[j]
            cash+=max(0.,net);fees+=cost;slippage+=gross-proceeds;trade_count+=1
            qty[j]=debt[j]=0.;due[j]=-1
        def buy(j,stake):
            nonlocal cash,fees,slippage,trade_count,alt_buys
            stake=min(cash,stake);lev=leverage if mode=="both" or (mode=="btc" and j==btc) or (mode=="alt" and j!=btc) else 1.
            gross=lev*stake/(1+fee);loan=(lev-1)*stake
            if gross<MINIMUM:return False
            q=gross/(px[j]*(1+slip));cost=gross*fee
            cash-=stake;qty[j]+=q;debt[j]+=loan;marks[j]=px[j];stale[j]=0
            fees+=cost;slippage+=gross-q*px[j];trade_count+=1;alt_buys+=int(j!=btc)
            if j!=btc:due[j]=i+3
            return True
        sell_mask=(qty>0)&((due>=0)&((due<=i)|forced[i]))
        sell_mask[btc]=i<end and qty[btc]>0 and not gate[i]
        for j in np.flatnonzero(sell_mask&quoted):sell(j)
        if i<end:
            if gate[i] and quoted[btc] and cash>=MINIMUM*(1+fee):buy(btc,cash)
            if i+3<=end:
                ok=events[i]&quoted&~forced[i]&(qty==0)&~held;ok[btc]=False
                ids=np.flatnonzero(ok);ids=ids[np.lexsort((ids,-score[i,ids]))]
                stake=(cash+value().sum())*.1
                slots=10-int(np.count_nonzero(qty)-int(qty[btc]>0))
                for j in ids[:max(0,slots)]:
                    if not buy(j,stake):break
        eq=float(cash+value().sum());curve.append(eq)
        if eq>0:max_notional=max(max_notional,float((qty*np.where(stale<=3,marks,0.)).sum()/eq))
        if i==end:break
        # End-of-day interest, conservatively applied before the low check.
        cost=debt*annual/365;debt+=cost;financing+=float(cost.sum())
        for j in np.flatnonzero((qty>0)&(debt>0)):
            if np.isfinite(low[i,j]):p=low[i,j];where="daily_low";checked_low+=1
            else:
                missing_low+=1;p=min(px[j],close[i,j]) if np.isfinite(px[j]) and np.isfinite(close[i,j]) else (close[i,j] if np.isfinite(close[i,j]) else np.nan);where="open_or_close_only"
            if np.isfinite(p) and p>0:
                buffer=100*(p/threshold(j)-1)
                min_buffer=buffer if min_buffer is None else min(min_buffer,buffer)
                if p<=threshold(j):liquidate(j,p,where)
        assert cash>=-1e-7
    final,dd=metrics(np.array(curve))
    return {"final":final,"dd":dd,"curve":curve,"fee":fees,"financing":financing,"slippage":slippage,"liquidations":liquidations,"trades":trade_count,"alt_buys":alt_buys,"checked_low_position_days":checked_low,"missing_low_position_days":missing_low,"min_liquidation_buffer_pct":min_buffer,"max_open_notional_to_equity":max_notional}
def main():
    market,meta=merge_market(DATA)
    assert meta["actual_end"]==str(END)
    d=protect(make_data(market,{},END),"guard");op=d["open"];close=np.full_like(op,np.nan);volume=close.copy();forced=np.zeros(op.shape,bool);btc=d["btc"]
    for j,s in enumerate(d["symbols"]):
        for day,v in market[s].items():
            if day in d["di"]:i=d["di"][day];close[i,j]=v[1];volume[i,j]=v[2]
        if s in EVENTS and EVENTS[s] in d["di"]:forced[d["di"][EVENTS[s]]:,j]=True
    e=d["eligible"].copy();e[:,btc]=False;x=features(close,volume,e);active=e&(x["a3"]<=np.log(.95))&(x["shock"]<=-2)
    events=rising(active)&np.isfinite(op)&(op>0)&(x["shock"]<=-3)&(x["liquidity"]>=20e6)
    gate=gates(close)["asym5_2"][:,btc];a=d["di"][str(START)];b=d["di"][str(END)]
    keep=events[a:b+1].any(axis=0);keep[btc]=True;symbols=np.array(d["symbols"])[keep].tolist();btc2=symbols.index("BTCUSDT")
    op,close,events,score,forced=(z[:,keep] for z in (op,close,events,-x["shock"],forced))
    lows=load_lows(DATA,market,d["dates"],symbols)
    allowed=set(json.loads((SITE/"venue-audit.json").read_text())["probe"]["venues"]["ndax_cad"]["assets"])
    mask=np.array([s[:-4] in allowed for s in symbols]);mask[btc2]=True
    variants=[]
    for universe,ev,fee,slip in (("original",events,.004,.001),("ndax_proxy",events&mask,.002,.005)):
        if universe=="original":
            test=simulate(op,close,lows,ev,score,forced,btc2,gate,a,b,1.,fee,slip)
            ref=run(op,ev,score,forced,btc2,gate,a,b,"dynamic",fee=fee)
            np.testing.assert_allclose(test["curve"],ref["curve"],rtol=1e-11,atol=1e-7)
        for mode in ("both","btc","alt"):
            for lev in LEVELS if mode=="both" else (1.5,2.,3.):
                for annual in ((0.,) if lev==1 else (.10,.20)):
                    r=simulate(op,close,lows,ev,score,forced,btc2,gate,a,b,lev,fee,slip,annual,mode=mode)
                    for q in r["liquidations"]:q["day"]=d["dates"][q.pop("i")];q["symbol"]=symbols[q.pop("asset")]
                    r.update(universe=universe,mode=mode,leverage=lev,annual_financing=annual,transaction_fee=fee,execution_allowance=slip)
                    variants.append(r)
                    print("LEVERAGE RESULT",json.dumps({k:v for k,v in r.items() if k!="curve"}),flush=True)
    save_json(SITE/"leverage-audit.json",{"start":str(START),"end":str(END),"dates":d["dates"][a:b+1],"variants":variants,"methodology":"Hypothetical isolated-margin longs, entry leverage fixed, no daily rebalance; 5% maintenance margin, full loss of isolated collateral on modeled liquidation; 10% or 20% annual financing on debt, charged daily; fees on gross notional, slippage each side. Original Binance USDT prices, NDAX proxy same Binance prices restricted to current NDAX catalog (not CAD returns), 0.2% fee and 0.5% execution allowance. Cached raw daily low if present, otherwise open/close only; liquidation counts are lower-information estimates, no intraday funding/mark/index prices or actual liquidation fees. No historical provider downloads, no changes to paper wallets; leverage unavailable at NDAX. Exact original 1x equivalence asserted."})
    print("LEVERAGE VERIFIED",len(variants),flush=True)
if __name__=="__main__":main()
