"""Unchanged EMA65 rules on the entire frozen BTC history, no news or tuning."""
import json
from datetime import date
import numpy as np
from .settings import DATA,SITE,days
from .multiyear import merge_market
from .recipes import ema,stateful
from .adaptive import execute
from .formulas import save_json

def main():
    market,meta=merge_market(DATA);end=date.fromisoformat(meta["actual_end"])
    btc=market["BTCUSDT"];dates=sorted(btc);close=np.array([btc[d][1] for d in dates])
    dev=np.r_[np.nan,(close/ema(close,65)-1)[:-1]]
    out=[]
    for a in (date(2023,1,1),date(2023,2,2),date(2023,3,7),date(2025,1,1)):
        for name,gate in (("hold",None),("ema65_2",stateful(dev,.02,-.02)),("ema65_5",stateful(dev,.05,-.05))):
            targets={str(a):{"BTCUSDT":1.}} if gate is None else {d:({"BTCUSDT":1.} if g else {}) for d,g in zip(dates,gate) if str(a)<=d<str(end)}
            cadence=10000 if gate is None else 1
            r=execute(market,targets,a,end,cadence=cadence)
            stress=execute(market,targets,a,end,cadence=cadence,fee=.008,curve=False)
            v={q["date"]:q["value"] for q in r["curve"]};prev=1000;annual={}
            for y in range(a.year,end.year+1):
                boundary=str(date(y+1,1,1)) if y<end.year else str(end)
                annual[str(y)]=100*(v[boundary]/prev-1);prev=v[boundary]
            row={"start":str(a),"end":str(end),"name":name,"final":r["final"],"drawdown":r["drawdown_pct"],"fees":r["fees"],"trades":r["trades"],"stress":stress["final"],"annual":annual,"entry_open":btc[str(a)][0],"end_open":btc[str(end)][0],"exposure":1 if gate is None else sum(bool(x) for x in targets.values())/len(targets)}
            out.append(row);print("BTC HISTORY",json.dumps(row),flush=True)
    save_json(SITE/"btc-trend-history.json",{"rows":out,"market":meta,"methodology":"Unchanged EMA65 from recipes.py, initialized Jan 1 2023, signal from previous close, exact existing engine, no end liquidation fee (marked at final open), same fees and stress. Jan 1 is cold start; Feb 2 matches earlier benchmark; Mar 7 has 65 prior observations. 2025 control reproduces recipe. History already explored."})
if __name__=="__main__":main()
