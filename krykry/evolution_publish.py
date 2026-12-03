import json
from pathlib import Path
from .evolution import FAMILIES_ACTIVE,VERSION,validate
from .formulas import save_json

def main():
    root=Path("evolution-artifacts");site=Path("site");out=[];meta=nmeta=None
    for f in FAMILIES_ACTIVE:
        x=validate(json.loads((root/("evolution-"+f)/"evolution-family.json").read_text()),f,meta,nmeta)
        if meta is None:meta=x["market"];nmeta=x["news"]
        out.append({k:x[k] for k in ("family","old_count","new_count","generation_stats","locked","features","btc","seconds")})
        save_json(site/("evolution-screen-"+f+".json"),{"family":f,"screen":x["screen"],"initial_parents":x["initial_parents"]})
    result={"version":VERSION,"market":meta,"news":nmeta,"old_count":sum(x["old_count"] for x in out),
      "new_count":sum(x["new_count"] for x in out),"families":out,
      "methodology":"Reuse V0.8 training scores of 80,000 original seeds. Four active families, 250 diverse training parents per family, two generations of 5,000 per family (30% exploration, 50% mutation, 20% crossover). Nonlinear binary rank predicates and AND interactions proposed from V0.9 training only; additive bonuses/penalties, not hard exclusions. All phases approximate screen. Validation 2024 only after evolution; 256 per family (64 original,192 novel), 48 exact verified,12 locked before later evaluation. Parent comparisons descriptive. No new data; all years previously examined. No prospective claim."}
    save_json(site/"evolution.json",result)
    y=json.loads((site/"evolution.json").read_text())
    assert y["old_count"]==80000 and y["new_count"]==40000 and sum(len(x["locked"]) for x in y["families"])==48
    print("EVOLUTION PUBLICATION VERIFIED",y["new_count"],"new seeds",48,"finalists")
if __name__=="__main__":main()
