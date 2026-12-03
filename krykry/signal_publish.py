import json
from pathlib import Path
from .signals import HORIZONS,VERSION,validate
from .formulas import save_json

def main():
    results=[];meta=nmeta=None
    for h in HORIZONS:
        r=validate(json.loads((Path("signal-artifacts")/f"signal-{h}"/"signal-horizon.json").read_text()),h,meta,nmeta)
        if meta is None:meta=r["market"];nmeta=r["news"]
        results.append({k:r[k] for k in ("horizon","tested","supported","checked","locked","btc","seconds")})
        save_json(Path("site")/f"signal-screen-{h}.json",{"horizon":h,"screen":r["screen"]})
    out={"version":VERSION,"market":meta,"news":nmeta,"horizons":results,"tested":sum(r["tested"] for r in results),
       "locked":sum(len(r["locked"]) for r in results),
       "methodology":"Prior-close rank predicates (20 indicators plus breadth), all single and two distinct feature predicates, triples expanded from top 24 training pairs. Entry open to horizon open, 0.4% fee and 0.1% slippage each side; missing exit conservatively zero. Daily equal-weight average; positive returns capped at 100% for discovery statistics, matched eligible altcoin average and BTC comparator. Score uses median and 20th percentile monthly minimum of absolute/relative edge. Minimum 150 events,45 dates,15 assets on training and validation. 160 training candidates evaluated on 2024, at most 12 positive score rules locked per horizon; no forced winners. Later dates not used in selection. Exact portfolios use up to 25 most liquid matching assets, maximum 20% target each, cash otherwise; all phases. Portfolio marks follow existing stale-price policy, unlike zero-exit signal stress. All years previously studied; overlapping labels and multiple testing prevent causal or prospective claims."}
    save_json(Path("site/signals.json"),out)
    x=json.loads(Path("site/signals.json").read_text())
    assert len(x["horizons"])==5 and x["locked"]==sum(len(r["locked"]) for r in x["horizons"])
    print("SIGNALS VERIFIED",x["tested"],"rules/horizons",x["locked"],"locked")
if __name__=="__main__":main()
