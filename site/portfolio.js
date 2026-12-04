/* Dependency-free portfolio dashboard; all values derived from persistent paper state. */
"use strict";
const money=x=>Number(x).toLocaleString("fr-CA",{style:"currency",currency:"CAD"});
const num=(x,d=2)=>Number(x).toLocaleString("fr-CA",{maximumFractionDigits:d,minimumFractionDigits:d});
const signed=(x,d=2)=>(x>0?"+":"")+num(x,d)+" %";
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const dateLabel=d=>new Date(d+"T12:00:00Z").toLocaleDateString("fr-CA",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"});
const isoTime=t=>t?new Date(t).toLocaleString("fr-CA",{timeZone:"America/Toronto",dateStyle:"medium",timeStyle:"short"}):"Non disponible";
const color=x=>x>0?"positive":x<0?"negative":"neutral";
const last=w=>w.history.at(-1);
function walletStats(w,initial){
 const equity=last(w)?.equity_cad??w.cash,ret=100*(equity/initial-1),closed=w.trades.filter(t=>t.side==="sell"&&Number.isFinite(t.pnl_cad)),wins=closed.filter(t=>t.pnl_cad>0).length;
 let peak=initial,dd=0;for(const h of w.history){peak=Math.max(peak,h.equity_cad);dd=Math.min(dd,100*(h.equity_cad/peak-1));}
 const realized=closed.reduce((a,t)=>a+t.pnl_cad,0);
 return {equity,ret,dd,closed:closed.length,wins,winRate:closed.length?100*wins/closed.length:null,realized,fees:w.fees,cash:w.cash,stale:last(w)?.stale??[],tradeCount:w.trades.length};
}
function series(s,range){
 const r=new Map(s.reference.history.map(h=>[h.day,h.equity_cad])),a=new Map(s.agent.history.map(h=>[h.day,h.equity_cad]));
 const dates=[...new Set([...r.keys(),...a.keys()])].sort();
 if(!dates.length)return [];
 const start=s.replay?.start??dates[0],live=s.replay?.live_from??start;
 const end=dates.at(-1),cutoff=range==="all"?start:range==="live"?live:new Date(Date.parse(end+"T00:00:00Z")-(Number(range)-1)*86400000).toISOString().slice(0,10);
 return dates.filter(d=>d>=cutoff).map(d=>({day:d,reference:r.get(d)??null,agent:a.get(d)??null,retrospective:d<live}));
}
function bounds(points,initial){
 const v=points.flatMap(p=>[p.reference,p.agent]).filter(Number.isFinite);
 if(!v.length)return [initial-10,initial+10];
 let lo=Math.min(initial,...v),hi=Math.max(initial,...v),pad=Math.max((hi-lo)*.09,initial*.004,1);
 return [lo-pad,hi+pad];
}
function pathFor(points,key,x,y){
 let pen=false,path="";
 points.forEach((p,i)=>{if(!Number.isFinite(p[key])){pen=false;return;}path+=(pen?"L":"M")+x(i).toFixed(2)+","+y(p[key]).toFixed(2)+" ";pen=true;});
 return path.trim();
}
if(typeof module!=="undefined")module.exports={walletStats,series,bounds,pathFor,esc};
if(typeof document!=="undefined"){
const $=id=>document.getElementById(id),DATA="https://raw.githubusercontent.com/leye0/krykry/results-store/paper.json";
let state,range="all",focusIndex=null,resizeObserver;
const row=(k,v)=>'<div class="kv"><span>'+esc(k)+'</span><strong>'+v+'</strong></div>';
const asset=s=>'<span class="asset"><span class="coin">'+esc(s.slice(0,2))+'</span>'+esc(s)+'</span>';
const tag=x=>'<span class="tag">'+esc(x)+'</span>';
const table=(head,rows)=>rows.length?'<div class="tablewrap"><table><thead><tr>'+head.map((h,i)=>'<th'+(i===1?' class="left"':'')+'>'+esc(h)+'</th>').join("")+'</tr></thead><tbody>'+rows.join("")+'</tbody></table></div>':'<div class="empty">Aucun élément à afficher.</div>';
function render(){
 const s=state,r=walletStats(s.reference,s.initial),a=walletStats(s.agent,s.initial),snap=s.snapshot??{},n=Object.keys(snap.universe??{}).length,delta=a.equity-r.equity;
 const metric=(label,value,detail,dot)=>'<div class="metric"><div class="label">'+(dot?'<i class="dot" style="background:'+dot+'"></i>':'')+esc(label)+'</div><div class="value">'+value+'</div><div class="detail">'+detail+'</div></div>';
 $("metrics").innerHTML=metric("Hybride algorithmique",money(r.equity),'<b class="'+color(r.ret)+'">'+signed(r.ret)+'</b> depuis le départ','#44dfb5')+metric("Agent LLM",money(a.equity),'<b class="'+color(a.ret)+'">'+signed(a.ret)+'</b> depuis le départ','#b4a0ff')+metric("Écart agent − hybride",'<span class="'+color(delta)+'">'+(delta>0?"+":"")+money(delta)+'</span>','Comparaison des derniers relevés')+metric("Univers négociable",num(n,0),num(100*(s.fee_rate??.002),2)+' % de frais / transaction');
 $("updated").innerHTML="Dernier relevé du marché<br><strong>"+esc(isoTime(snap.captured_at))+" · heure de Montréal</strong>";
 $("sessionDate").textContent=snap.day?dateLabel(snap.day)+" · UTC":"Aucun relevé";
 $("signals").innerHTML='<div class="signal"><div><div class="eyebrow">BITCOIN · EMA65</div><h3 style="margin-top:6px">'+(snap.btc_gate?"Tendance active":"Tendance inactive")+'</h3></div><span class="state '+(snap.btc_gate?"on":"")+'">'+(snap.btc_gate?"ACHAT":"ATTENTE")+'</span></div>'+row("Rebonds détectés",esc(snap.candidates?.length??0))+row("Candidats",esc(snap.candidates?.join(", ")||"Aucun"));
 $("sessionMetrics").innerHTML=row("Hybride · dernier relevé",esc(s.reference.last_day??"—"))+row("LLM · dernière décision",esc(s.agent.last_day&&last(s.agent)?.phase!=="retrospective"?s.agent.last_day:"Pas encore"))+row("Erreurs de carnet",esc(Object.keys(snap.errors??{}).length))+row("Positions à prix périmé",esc(r.stale.length+a.stale.length));
 $("methodNote").innerHTML=s.replay?'<strong>Rejeu historique · '+esc(dateLabel(s.replay.start))+' → '+esc(dateLabel(s.replay.end))+'</strong><br>Les deux portefeuilles ont le même historique algorithmique jusqu’au '+esc(dateLabel(s.replay.end))+'. Les décisions du LLM ne sont jamais rétroactives. Prix NDAX CAD historiques, frais '+num(100*s.replay.historical_fee)+' %, allowance d’exécution estimée '+num(100*s.replay.historical_execution_allowance_per_side)+' % par côté. Phase prospective à partir du '+esc(dateLabel(s.replay.live_from))+'.':'<strong>Simulation prospective.</strong> Les transactions utilisent les carnets publics de la plateforme.';
 $("holdings").innerHTML=[["reference","Hybride",r],["agent","Agent LLM",a]].map(([k,label,v])=>{
 const w=s[k],cashPct=v.equity>0?Math.max(0,Math.min(100,100*w.cash/v.equity)):0;
 const entries=Object.entries(w.positions);
 return '<div style="margin-bottom:20px"><div class="row" style="justify-content:space-between"><h3>'+label+'</h3><span class="sub">'+money(v.equity)+'</span></div><div class="alloc" role="img" aria-label="Liquidités '+num(cashPct,1)+' %"><span class="cash" style="width:'+cashPct+'%"></span><span class="risk" style="width:'+(100-cashPct)+'%"></span></div><div class="allocLabels"><span>Liquidités · '+num(cashPct,1)+' %</span><span>Investi · '+num(100-cashPct,1)+' %</span></div>'+row("Liquidités",money(w.cash))+(entries.length?entries.map(([sym,p])=>row(sym+" · "+num(p.qty,Math.abs(p.qty)<1?8:3),p.mark===null||p.mark===undefined?"Non valorisé":money(p.mark)+(v.stale.includes(sym)?" ⚠":""))).join(""):'<div class="empty" style="padding:10px">Aucune position ouverte</div>')+'</div>';
 }).join("");
 $("stats").innerHTML='<div class="tablewrap"><table><thead><tr><th>Mesure</th><th>Hybride</th><th>LLM</th></tr></thead><tbody>'+[["Rendement",signed(r.ret),signed(a.ret)],["Repli maximal",signed(r.dd),signed(a.dd)],["Transactions",r.tradeCount,a.tradeCount],["Ventes clôturées",r.closed,a.closed],["Taux gagnant",r.winRate===null?"—":num(r.winRate,1)+" %",a.winRate===null?"—":num(a.winRate,1)+" %"],["Gains réalisés nets",money(r.realized),money(a.realized)],["Frais cumulés",money(r.fees),money(a.fees)]].map(z=>'<tr><td>'+esc(z[0])+'</td><td>'+esc(z[1])+'</td><td>'+esc(z[2])+'</td></tr>').join("")+'</tbody></table></div><p class="sub">Les statistiques historiques communes sont incluses dans les deux portefeuilles.</p>';
 $("quotes").innerHTML=Object.entries(snap.quotes??{}).map(([sym,q])=>'<div class="quote"><div>'+asset(sym)+'<small>Carnet observé</small></div><div><strong>'+money((q.bid+q.ask)/2)+'</strong><small>Écart '+num(100*(q.ask-q.bid)/((q.bid+q.ask)/2),3)+' %</small></div></div>').join("")||'<p class="sub">Aucun carnet observé disponible.</p>';
 const decisions=s.decisions??[];$("decisionCount").textContent=decisions.length+" décision"+(decisions.length!==1?"s":"");
 $("decisionList").innerHTML=decisions.length?decisions.slice().reverse().map(d=>'<article class="decision"><div class="date">'+esc(isoTime(d.timestamp))+' · '+esc(d.day)+'</div><h3>'+esc(d.request?.orders?.length?d.request.orders.length+" ordre(s) demandé(s)":"Conserver les liquidités / positions")+'</h3><p>'+esc(d.request?.reason)+'</p><p class="sub">'+esc((d.outcomes??[]).map(o=>o.order.symbol+" "+o.order.side+" : "+(o.filled?"exécuté (virtuel)":"refusé")).join(" · ")||"Aucun ordre")+'</p></article>').join(""):'<div class="empty">Aucune décision LLM prospective enregistrée depuis le raccordement. Le rejeu historique n’est pas une décision du LLM.</div>';
 renderTrades();renderMarkets();renderChart();
}
function renderTrades(){
 if(!state)return;
 const wallet=state[$("tradeWallet").value],phase=$("tradePhase").value,q=$("tradeSearch").value.trim().toUpperCase();
 const ts=wallet.trades.filter(t=>(phase==="all"||(phase==="retrospective")===(t.phase==="retrospective"))&&(!q||t.symbol.includes(q))).slice().reverse();
 $("tradeCount").textContent=ts.length+" transaction(s) affichée(s) sur "+wallet.trades.length;
 $("tradeTable").innerHTML=table(["Date UTC","Actif","Phase","Sens","Quantité","Prix CAD","Montant","Frais","P&L net"],ts.map(t=>'<tr><td>'+esc(t.day)+'</td><td class="left">'+asset(t.symbol)+'</td><td>'+tag(t.phase==="retrospective"?"Rejeu":"Prospectif")+'</td><td class="'+(t.side==="buy"?"buy":"sell")+'">'+(t.side==="buy"?"ACHAT":"VENTE")+'</td><td>'+num(t.quantity,Math.abs(t.quantity)<1?8:3)+'</td><td>'+esc(Number(t.vwap).toPrecision(7))+'</td><td>'+money(t.notional_cad)+'</td><td>'+money(t.fee_cad)+'</td><td class="'+color(t.pnl_cad)+'">'+(t.pnl_cad===null||t.pnl_cad===undefined?"—":money(t.pnl_cad))+'</td></tr>'));
}
function renderMarkets(){
 if(!state)return;const snap=state.snapshot??{},q=$("marketSearch").value.trim().toUpperCase(),sort=$("marketSort").value,items=Object.entries(snap.universe??{}).filter(([s])=>s.includes(q));
 const cmp={liquidity:(a,b)=>b[1].liquidity_usdt-a[1].liquidity_usdt,shock:(a,b)=>a[1].shock-b[1].shock,change:(a,b)=>b[1].return3-a[1].return3,name:(a,b)=>a[0].localeCompare(b[0])};items.sort(cmp[sort]);
 $("marketCount").textContent=items.length+" actifs affichés";
 $("marketTable").innerHTML=table(["Actif","Signal","Dernière clôture USDT","Variation 3 j","Choc (σ)","Liquidité 30 j USDT"],items.map(([s,m])=>'<tr><td>'+asset(s)+'</td><td class="left">'+((snap.candidates??[]).includes(s)?'<span class="positive">REBOND</span>':s==="BTC"&&snap.btc_gate?'<span class="positive">EMA ACTIF</span>':tag("Veille"))+'</td><td>'+esc(Number(m.close_usdt).toPrecision(6))+'</td><td class="'+color(m.return3)+'">'+signed(100*m.return3)+'</td><td class="'+(m.shock<=-3?"negative":"neutral")+'">'+num(m.shock)+'</td><td>'+num(m.liquidity_usdt/1e6,1)+' M</td></tr>'));
}
function renderChart(){
 if(!state)return;const box=$("chart"),points=series(state,range);
 if(!points.length){box.innerHTML='<div class="empty">Aucun relevé pour cette période.</div>';$("chartNote").textContent="";return;}
 const W=Math.max(280,box.clientWidth),H=Math.max(250,box.clientHeight),L=W<400?45:66,R=14,T=16,B=29,iw=W-L-R,ih=H-T-B;
 const [lo,hi]=bounds(points,state.initial),x=i=>L+(points.length===1?iw/2:iw*i/(points.length-1)),y=v=>T+ih*(hi-v)/(hi-lo);
 const histEnd=points.findLastIndex(p=>p.retrospective),split=histEnd>=0?(histEnd===points.length-1?L+iw:(x(histEnd)+x(histEnd+1))/2):L;
 let svg='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Courbes de valeur liquidative de l’hybride et du LLM"><defs><linearGradient id="equityArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#44dfb5" stop-opacity=".18"/><stop offset="1" stop-color="#44dfb5" stop-opacity="0"/></linearGradient></defs>';
 if(histEnd>=0)svg+='<rect x="'+L+'" y="'+T+'" width="'+Math.max(0,split-L)+'" height="'+ih+'" fill="#26334a" opacity=".34"/>';
 for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4,yy=y(v);svg+='<line class="gridline" x1="'+L+'" x2="'+(W-R)+'" y1="'+yy+'" y2="'+yy+'"/><text class="axis" x="'+(L-8)+'" y="'+(yy+4)+'" text-anchor="end">'+num(v,0)+'</text>';}
 svg+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y(state.initial)+'" y2="'+y(state.initial)+'" stroke="#8899b0" stroke-dasharray="5 5" opacity=".55"/>';
 if(histEnd>=0&&histEnd<points.length-1)svg+='<line x1="'+split+'" x2="'+split+'" y1="'+T+'" y2="'+(H-B)+'" stroke="#b4a0ff" stroke-dasharray="4 4"/>';
 const rp=pathFor(points,"reference",x,y),ap=pathFor(points,"agent",x,y);
 if(points.every(p=>Number.isFinite(p.reference))&&points.length>1)svg+='<path d="'+rp+' L'+x(points.length-1)+','+(H-B)+' L'+x(0)+','+(H-B)+' Z" fill="url(#equityArea)"/>';
 svg+='<path d="'+rp+'" stroke="#44dfb5" stroke-width="2.6" fill="none" stroke-linejoin="round"/><path d="'+ap+'" stroke="#b4a0ff" stroke-width="1.8" stroke-dasharray="5 5" fill="none" stroke-linejoin="round"/>';
 for(const key of ["reference","agent"]){const i=points.findLastIndex(p=>Number.isFinite(p[key]));if(i>=0)svg+='<circle cx="'+x(i)+'" cy="'+y(points[i][key])+'" r="4" fill="'+(key==="reference"?"#44dfb5":"#b4a0ff")+'"/>';}
 const ticks=Math.min(points.length,W<420?4:6);
 for(let k=0;k<ticks;k++){const i=ticks===1?0:Math.round(k*(points.length-1)/(ticks-1));svg+='<text class="axis" x="'+x(i)+'" y="'+(H-7)+'" text-anchor="'+(k===0&&ticks>1?"start":k===ticks-1&&ticks>1?"end":"middle")+'">'+esc(points[i].day.slice(5).replace("-","/"))+'</text>';}
 const cursor='<g id="crosshair" visibility="hidden"><line class="cursor" id="crossline" x1="0" x2="0" y1="'+T+'" y2="'+(H-B)+'"/><circle id="crossr" r="4" fill="#44dfb5"/><circle id="crossa" r="4" fill="#b4a0ff"/></g>';
 box.innerHTML=svg+cursor+'</svg><div id="chartTip" class="tip" hidden></div>';
 box.tabIndex=0;box.setAttribute("aria-label","Graphique interactif. Flèches gauche et droite pour parcourir les dates.");
 function show(i){i=Math.max(0,Math.min(points.length-1,i));focusIndex=i;const p=points[i],xx=x(i),tip=$("chartTip");$("crosshair").setAttribute("visibility","visible");$("crossline").setAttribute("x1",xx);$("crossline").setAttribute("x2",xx);
 for(const [id,key] of [["crossr","reference"],["crossa","agent"]]){const c=$(id);c.setAttribute("visibility",Number.isFinite(p[key])?"visible":"hidden");c.setAttribute("cx",xx);if(Number.isFinite(p[key]))c.setAttribute("cy",y(p[key]));}
 tip.innerHTML='<b>'+esc(dateLabel(p.day))+'</b><div><span>Hybride</span><strong class="positive">'+(p.reference===null?"—":money(p.reference))+'</strong></div><div><span>LLM</span><strong style="color:var(--purple)">'+(p.agent===null?"—":money(p.agent))+'</strong></div><small class="sub">'+(p.retrospective?"Rejeu historique":"Prospectif")+'</small>';tip.hidden=false;tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,xx+12))+"px";tip.style.top="8px";
 }
 box.onpointermove=e=>{const rect=box.getBoundingClientRect();show(points.length===1?0:Math.round((e.clientX-rect.left-L)/iw*(points.length-1)));};box.onpointerdown=box.onpointermove;box.onpointerleave=()=>{$("chartTip").hidden=true;$("crosshair").setAttribute("visibility","hidden");};box.onkeydown=e=>{if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();show((focusIndex??points.length-1)+(e.key==="ArrowRight"?1:-1));}};
 $("chartNote").textContent=dateLabel(points[0].day)+" – "+dateLabel(points.at(-1).day)+" · "+points.length+" relevés. Ligne pointillée : capital initial. Valeurs LLM absentes non extrapolées.";
}
async function load(){
 const button=$("refresh");button.disabled=true;
 try{const response=await fetch(DATA+"?t="+Date.now(),{cache:"no-store"});if(!response.ok)throw Error("HTTP "+response.status);const s=await response.json();if(s.mode!=="PAPER_ONLY"||!s.reference||!s.agent||!Number.isFinite(s.initial))throw Error("Données de simulation invalides");state=s;$("loading").hidden=true;$("dashboard").hidden=$("simulationView").value!=="legacy";render();}
 catch(e){$("loading").hidden=$("simulationView").value!=="legacy";$("loading").className="err";$("loading").textContent="Impossible de lire la dernière session : "+e.message+(state?". Les données précédemment chargées sont conservées.":"");}
 finally{button.disabled=false;}
}
for(const id of ["tradeWallet","tradePhase","tradeSearch"])$(id).addEventListener(id==="tradeSearch"?"input":"change",renderTrades);
for(const id of ["marketSort","marketSearch"])$(id).addEventListener(id==="marketSearch"?"input":"change",renderMarkets);
$("ranges").addEventListener("click",e=>{const b=e.target.closest("button[data-range]");if(!b)return;range=b.dataset.range;focusIndex=null;for(const v of $("ranges").querySelectorAll("button")){v.classList.toggle("active",v===b);v.setAttribute("aria-pressed",String(v===b));}renderChart();});
window.addEventListener("krykry-legacy-view",()=>{if(state){$("loading").hidden=true;$("dashboard").hidden=false;render();}else load();});$("refresh").addEventListener("click",()=>{if($("simulationView").value==="legacy")load();});if(typeof ResizeObserver!=="undefined"){resizeObserver=new ResizeObserver(()=>{if(state&&!$("dashboard").hidden)renderChart();});resizeObserver.observe($("chart"));}else window.addEventListener("resize",renderChart);
if($("simulationView").value==="legacy")load();
}
