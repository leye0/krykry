/* Main dashboard selector. Original NDAX history stays separate. */
"use strict";
(()=>{
const configs=[
 {id:"ndax_1x",label:"NDAX · 1×",color:"#60a5fa",unit:"CAD"},
 {id:"hyperliquid_1x",label:"Hyperliquid · 1×",color:"#44dfb5",unit:"USDC"},
 {id:"hyperliquid_2x",label:"Hyperliquid · 2×",color:"#f4c87b",unit:"USDC"}
];
function selected(view){return view==="all"?configs:configs.filter(c=>c.id===view);}
function points(s,view,range="all"){
 const keys=selected(view).map(c=>c.id),maps=keys.map(k=>new Map(s.wallets[k].history.map(h=>[h.day,h.equity_cad])));
 const dates=[...new Set(maps.flatMap(m=>[...m.keys()]))].sort();
 const cutoff=range==="all"||!dates.length?"":new Date(Date.parse(dates.at(-1)+"T00:00:00Z")-(Number(range)-1)*86400000).toISOString().slice(0,10);
 return dates.filter(d=>d>=cutoff).map(day=>({day,values:Object.fromEntries(keys.map((k,i)=>[k,maps[i].get(day)??null]))}));
}
function metrics(w,initial){
 let peak=initial,dd=0;for(const h of w.history){peak=Math.max(peak,h.equity_cad);dd=Math.min(dd,100*(h.equity_cad/peak-1));}
 const equity=w.history.at(-1)?.equity_cad??null;
 return {equity,ret:equity===null?null:100*(equity/initial-1),dd};
}
if(typeof module!=="undefined")module.exports={selected,points,metrics};
if(typeof document==="undefined")return;
const $=id=>document.getElementById(id),view=$("simulationView");
const num=(x,n=2)=>Number.isFinite(x)?x.toLocaleString("fr-CA",{minimumFractionDigits:n,maximumFractionDigits:n}):"—";
const cad=x=>Number.isFinite(x)?x.toLocaleString("fr-CA",{style:"currency",currency:"CAD"}):"—";
const pct=x=>Number.isFinite(x)?(x>0?"+":"")+num(x)+" %":"—";
const cls=x=>x>0?"positive":x<0?"negative":"neutral";
function el(tag,text,parent,className){const e=document.createElement(tag);if(text!==null)e.textContent=text;if(className)e.className=className;parent.append(e);return e}
function clear(id){const e=$(id);e.replaceChildren();return e}
function table(id,head,rows){const root=clear(id);if(!rows.length){el("div","Aucun élément à afficher.",root,"empty");return;}const t=el("table",null,el("div",null,root,"tablewrap")),tr=el("tr",null,el("thead",null,t));head.forEach(x=>el("th",x,tr));const body=el("tbody",null,t);rows.forEach(row=>{const r=el("tr",null,body);row.forEach(x=>el("td",String(x??"—"),r));});}
let state,range="all",pending=null;
function render(){
 if(view.value==="legacy"||!state)return;
 const s=state,cs=selected(view.value),snap=s.snapshot;
 $("updated").textContent="Dernière session · "+new Date(snap.observed_at).toLocaleString("fr-CA",{timeZone:"America/Toronto"});
 $("comparisonStatus").textContent="Depuis le "+s.start_day+" · "+snap.common_market_count+" marchés communs · "+snap.signal_count+" actifs avec signaux · BTC "+(snap.btc_gate?"actif":"inactif")+" · Candidats : "+(snap.candidates.join(", ")||"aucun");
 if(s.replay)$("comparisonStatus").textContent+=" · Rejeu du "+s.replay.start+" au "+s.replay.end+" · Prospectif depuis le "+s.replay.live_from; 
 const cards=clear("comparisonCards"),legend=clear("comparisonLegend");
 for(const c of cs){const w=s.wallets[c.id],m=metrics(w,s.initial_cad),card=el("div",null,cards,"metric");el("div",c.label,card,"label").style.color=c.color;el("div",cad(m.equity),card,"value");el("div",pct(m.ret)+" depuis le départ",card,"detail "+cls(m.ret));const l=el("span",null,legend),dot=el("i",null,l,"dot");dot.style.background=c.color;el("span",c.label,l);}
 table("comparisonStats",["Mesure",...cs.map(c=>c.label)],[
 ["Rendement",...cs.map(c=>pct(metrics(s.wallets[c.id],s.initial_cad).ret))],
 ["Drawdown maximal",...cs.map(c=>pct(metrics(s.wallets[c.id],s.initial_cad).dd))],
 ["Liquidités",...cs.map(c=>num(s.wallets[c.id].cash)+" "+c.unit)],
 ["Frais cumulés",...cs.map(c=>num(s.wallets[c.id].fees)+" "+c.unit)],
 ["Funding net payé",...cs.map(c=>c.unit==="CAD"?"—":num(s.wallets[c.id].funding_paid)+" USDC")],
 ["Liquidations",...cs.map(c=>c.unit==="CAD"?"—":s.wallets[c.id].liquidations)],
 ["Transactions",...cs.map(c=>s.wallets[c.id].trades.length)]
 ]);
 const positions=cs.flatMap(c=>Object.entries(s.wallets[c.id].positions).map(([sym,p])=>[c.label,sym,num(p.qty,8),c.unit==="CAD"?num(p.mark)+" CAD":num(p.margin)+" USDC (marge)",p.due??"—"]));
 table("comparisonPositions",["Configuration","Actif","Quantité","Valeur / marge","Échéance"],positions);
 const trades=cs.flatMap(c=>s.wallets[c.id].trades.map(t=>({c,t}))).sort((a,b)=>b.t.day.localeCompare(a.t.day));
 table("comparisonTrades",["Date UTC","Phase","Configuration","Actif","Sens","Quantité","Notionnel","Frais"],trades.map(({c,t})=>[t.day,t.phase==="retrospective"?"Rejeu":"Prospectif",c.label,t.symbol,({buy:"ACHAT",sell:"VENTE",liquidation:"LIQUIDATION"})[t.side]??t.side,num(t.qty??t.quantity,8),Number.isFinite(t.notional_usdc??t.notional_cad)?num(t.notional_usdc??t.notional_cad)+" "+c.unit:"—",Number.isFinite(t.fee_usdc??t.fee_cad)?num(t.fee_usdc??t.fee_cad)+" "+c.unit:"—"]));
 table("comparisonHistory",["Date UTC","Phase",...cs.map(c=>c.label)],points(s,view.value).reverse().map(p=>[p.day,s.replay&&p.day<s.replay.live_from?"Rejeu":"Prospectif",...cs.map(c=>cad(p.values[c.id]))]));
 chart();
}
function chart(){
 if(!state||view.value==="legacy")return;
 const root=clear("comparisonChart"),cs=selected(view.value),ps=points(state,view.value,range);
 if(!ps.length){el("div","Aucun relevé.",root,"empty");return;}
 const W=Math.max(280,root.clientWidth),H=Math.max(250,root.clientHeight),L=55,R=15,T=15,B=28;
 const vals=ps.flatMap(p=>Object.values(p.values)).filter(Number.isFinite),initial=state.initial_cad;
 let lo=Math.min(initial,...vals),hi=Math.max(initial,...vals),pad=Math.max(4,(hi-lo)*.09);lo-=pad;hi+=pad;
 const x=i=>ps.length===1?(W+L-R)/2:L+i*(W-L-R)/(ps.length-1),y=v=>T+(hi-v)*(H-T-B)/(hi-lo);
 const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");svg.setAttribute("viewBox","0 0 "+W+" "+H);svg.setAttribute("role","img");svg.setAttribute("aria-label","Courbes de capital en CAD");root.append(svg);
 function shape(tag,attr,text){let e=document.createElementNS(svg.namespaceURI,tag);Object.entries(attr).forEach(([k,v])=>e.setAttribute(k,v));if(text!==undefined)e.textContent=text;svg.append(e);return e}
 const hist=state.replay?ps.findLastIndex(p=>p.day<state.replay.live_from):-1;if(hist>=0){const edge=hist===ps.length-1?W-R:(x(hist)+x(hist+1))/2;shape("rect",{x:L,y:T,width:Math.max(0,edge-L),height:H-T-B,fill:"#26334a",opacity:".4"});}
 for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4;shape("line",{x1:L,x2:W-R,y1:y(v),y2:y(v),class:"gridline"});shape("text",{x:L-7,y:y(v)+4,"text-anchor":"end",class:"axis"},num(v,0));}
 shape("line",{x1:L,x2:W-R,y1:y(initial),y2:y(initial),stroke:"#8899b0","stroke-dasharray":"5 5"});
 for(const c of cs){let d="",pen=false;ps.forEach((p,i)=>{const v=p.values[c.id];if(!Number.isFinite(v)){pen=false;return;}d+=(pen?"L":"M")+x(i)+","+y(v)+" ";pen=true;});shape("path",{d,stroke:c.color,"stroke-width":2.5,fill:"none","stroke-dasharray":c.id==="hyperliquid_2x"?"5 3":"none"});const i=ps.findLastIndex(p=>Number.isFinite(p.values[c.id]));if(i>=0)shape("circle",{cx:x(i),cy:y(ps[i].values[c.id]),r:3,fill:c.color});}
 const ticks=Math.min(ps.length,5);for(let j=0;j<ticks;j++){const i=ticks===1?0:Math.round(j*(ps.length-1)/(ticks-1));shape("text",{x:x(i),y:H-6,class:"axis","text-anchor":i===0&&ticks>1?"start":i===ps.length-1&&ticks>1?"end":"middle"},ps[i].day.slice(5));}
 const line=shape("line",{x1:L,x2:L,y1:T,y2:H-B,class:"cursor",visibility:"hidden"}),tip=el("div",null,root,"tip");tip.hidden=true;let current=ps.length-1;
 function show(i){current=Math.max(0,Math.min(ps.length-1,i));const p=ps[current],xx=x(current);line.setAttribute("x1",xx);line.setAttribute("x2",xx);line.setAttribute("visibility","visible");tip.replaceChildren();el("b",p.day+(state.replay&&p.day<state.replay.live_from?" · Rejeu":" · Prospectif"),tip);for(const c of cs){const r=el("div",null,tip);el("span",c.label,r);el("strong",cad(p.values[c.id]),r).style.color=c.color;}tip.hidden=false;tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,xx+10))+"px";tip.style.top="8px";}
 root.tabIndex=0;root.onpointermove=e=>show(ps.length===1?0:Math.round((e.clientX-root.getBoundingClientRect().left-L)/(W-L-R)*(ps.length-1)));root.onpointerdown=root.onpointermove;root.onpointerleave=()=>{tip.hidden=true;line.setAttribute("visibility","hidden");};root.onkeydown=e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();show(current+(e.key==="ArrowRight"?1:-1));}};
}
async function load(){
 if(pending)return pending;
 pending=(async()=>{try{$("comparisonStatus").textContent="Lecture des résultats persistants…";const r=await fetch("https://raw.githubusercontent.com/leye0/krykry/results-store/venue-comparison.json?t="+Date.now(),{cache:"no-store"});if(!r.ok)throw Error("HTTP "+r.status);const s=await r.json();if(s.mode!=="PAPER_ONLY"||s.schema!==1||!Number.isFinite(s.initial_cad)||configs.some(c=>!Array.isArray(s.wallets?.[c.id]?.history)))throw Error("Données invalides");state=s;render();}catch(e){$("comparisonStatus").textContent="Impossible de charger le comparatif : "+e.message+(state?" · dernières données conservées":"");}finally{pending=null;}})();return pending;
}
function change(){
 const legacy=view.value==="legacy";$("legacyNav").hidden=!legacy;$("comparison").hidden=legacy;$("dashboard").hidden=true;$("loading").hidden=true;
 $("viewEyebrow").textContent=legacy?"EXPÉRIENCE PROSPECTIVE · NDAX CAD":"EXPÉRIENCE PROSPECTIVE · COMPARATIF";
 $("viewDescription").textContent=legacy?"Deux portefeuilles. Un marché. Des décisions indépendantes.":"Même stratégie, même univers, trois configurations indépendantes.";
 if(legacy){window.dispatchEvent(new Event("krykry-legacy-view"));return;}
 if(state)render();else load();
}
view.addEventListener("change",change);$("refresh").addEventListener("click",()=>{if(view.value!=="legacy")load();});
$("comparisonRanges").addEventListener("click",e=>{const b=e.target.closest("button[data-range]");if(!b)return;range=b.dataset.range;for(const x of $("comparisonRanges").querySelectorAll("button")){x.classList.toggle("active",x===b);x.setAttribute("aria-pressed",String(x===b));}chart();});
if(typeof ResizeObserver!=="undefined")new ResizeObserver(()=>{if(view.value!=="legacy")chart();}).observe($("comparisonChart"));else window.addEventListener("resize",chart);
change();
})();
