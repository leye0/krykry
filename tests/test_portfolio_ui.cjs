const test=require("node:test"),assert=require("node:assert/strict"),{walletStats,series,bounds,pathFor,esc}=require("../site/portfolio.js");
const ref={cash:973.47,fees:5.48,trades:[{side:"sell",pnl_cad:-43},{side:"sell",pnl_cad:16}],history:[{day:"2026-09-04",equity_cad:990},{day:"2026-09-05",equity_cad:1100},{day:"2026-12-03",equity_cad:973.47},{day:"2026-12-04",equity_cad:973.47}]};
const state={initial:1000,reference:ref,agent:{...ref,history:ref.history.slice(0,-1)},replay:{start:"2026-09-04",live_from:"2026-12-04"}};
test("stats reflect actual wallet and initial peak",()=>{const r=walletStats(ref,1000);assert.equal(r.equity,973.47);assert.ok(Math.abs(r.ret+2.653)<1e-8);assert.ok(Math.abs(r.dd-100*(973.47/1100-1))<1e-8);assert.equal(r.winRate,50);assert.equal(r.realized,-27)});
test("shared history and no forward fill",()=>{const p=series(state,"all");assert.equal(p.length,4);assert.equal(p.at(-1).agent,null);assert.equal(p[0].retrospective,true);assert.deepEqual(series(state,"live"),[p.at(-1)]);assert.equal(series(state,"7").length,2)});
test("paths stop at missing values",()=>{const p=[{reference:1000},{reference:null},{reference:900}];assert.equal(pathFor(p,"reference",i=>i,v=>v),"M0.00,1000.00 M2.00,900.00");const [lo,hi]=bounds(p,1000);assert.ok(lo<900&&hi>1000)});
test("untrusted notes escaped",()=>assert.equal(esc('<script>"&'),"&lt;script&gt;&quot;&amp;"));

const cmp=require("../site/comparison-ui.js");
test("comparison dropdown selects only requested configuration",()=>{
 assert.equal(cmp.selected("all").length,3);
 assert.deepEqual(cmp.selected("hyperliquid_2x").map(c=>c.id),["hyperliquid_2x"]);
 assert.equal(cmp.selected("legacy").length,0);
});
test("comparison history aligns dates without invented observations",()=>{
 const w={history:[{day:"2026-12-04",equity_cad:1000},{day:"2026-12-05",equity_cad:900}]};
 const s={wallets:{ndax_1x:w,hyperliquid_1x:{history:w.history.slice(0,1)},hyperliquid_2x:w}};
 const p=cmp.points(s,"all");assert.equal(p.length,2);assert.equal(p[1].values.hyperliquid_1x,null);assert.equal(cmp.points(s,"ndax_1x").length,2);
 assert.equal(cmp.metrics(w,1000).equity,900);assert.ok(Math.abs(cmp.metrics(w,1000).dd+10)<1e-8);
});
