/* Pure deterministic descriptive rankings; never changes the locked candidates. */
(function(root){
  const periods=["train","validation","test","observed_2026"];
  function metrics(r){
    const years=periods.map(p=>r[p].final);
    return {positive:years.filter(v=>v>1000).length,worst:Math.min(...years),
      total:r.continuous.final,dd:r.continuous.drawdown_pct,
      test:r.test.final,stress:Math.min(r.test.final,r.test_delay.final,r.test_high_fee.final)};
  }
  function flatten(data){
    return data.families.flatMap(f=>f.locked.map((r,i)=>({...r,lockedRank:i+1,metrics:metrics(r)})));
  }
  const orders={
    stability:["positive","worst","total","dd"],
    total:["total","positive","worst"],
    risk:["dd","total"],
    test:["test","stress","total"],
    stress:["stress","positive","total"]
  };
  function rank(rows,sort="stability"){
    return [...rows].sort((a,b)=>{
      if(sort==="locked") return a.lockedRank-b.lockedRank || a.config.family.localeCompare(b.config.family) || a.config.seed-b.config.seed;
      for(const key of orders[sort]||orders.stability){
        const d=b.metrics[key]-a.metrics[key]; if(d) return d;
      }
      return a.config.family.localeCompare(b.config.family)||a.config.seed-b.config.seed;
    });
  }
  const api={periods,metrics,flatten,rank};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;
  else root.FormulaRanking=api;
})(typeof globalThis!=="undefined"?globalThis:this);
