"""Validate all five independent phase artifacts, then publish the dashboard."""
import json
from pathlib import Path
from .formulas import FAMILIES,PER_FAMILY,save_json
from .phases import check_family,VERSION

def main():
    root=Path("phase-artifacts");site=Path("site")
    output=[]; meta=nmeta=btc=None
    for family in FAMILIES:
        p=root/("phase-"+family)/"phase-family.json"
        obj=check_family(json.loads(p.read_text()),family,meta,nmeta)
        if meta is None: meta=obj["market"];nmeta=obj["news"];btc=obj["btc"]
        if obj["btc"]!=btc: raise ValueError("inconsistent BTC benchmark")
        output.append({k:obj[k] for k in ("family","count","locked","seconds")})
        save_json(site/("phase-screen-"+family+".json"),{"family":family,"count":PER_FAMILY,"rows":obj["screen"]})
    result={"version":VERSION,"count":PER_FAMILY*len(output),"features":obj["features"],"market":meta,"news":nmeta,"btc":btc,"families":output,
       "methodology":"Same V0.6 seed definitions, every phase from 0 through cadence-1. Each phase starts with 1000 USDT at its first rebalance, ends on the same date; up to 29 days of initial cash waiting. Phase screen approximates target turnover; finalist execution uses shared per-asset engine. Score = equal-weighted median and 10th percentile of log growth minus half drawdown. Train 2023, validate 2024, lock before 2025/2026 evaluation. All years have already been studied; not prospective. Phase medians are statistics, not a single investable portfolio."}
    save_json(site/"phases.json",result)
    checked=json.loads((site/"phases.json").read_text())
    assert checked["count"]==100000 and sum(len(f["locked"]) for f in checked["families"])==60
    print("PUBLICATION VERIFIED",checked["count"],"seeds",60,"finalists")
if __name__=="__main__":main()
