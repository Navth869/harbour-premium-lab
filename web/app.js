'use strict';
const el = id => document.getElementById(id);
const money = v => 'HK$' + v.toLocaleString('en-HK', {maximumFractionDigits:2});
const form = el('form');
let db, applied;
function renderSurvival(){
  if(!db) return;
  const d=db.lapseDemo,a=d.examples[Number(el('cohort').value)],y=Number(el('horizon').value)-1;
  const pct=v=>(100*v).toFixed(1)+'%';
  const range=q=>pct(q[0])+' to '+pct(q[2]);
  el('experience').textContent='Simulated year '+(y+1)+': '+a.lapses[y]+' lapse events over '+a.exposure[y].toFixed(2)+' policy-years of exposure.';
  el('conditionalRisk').textContent=pct(a.conditional[y][1]);
  el('persist').textContent=pct(a.survival[y][1]);
  el('credible').textContent='90% posterior credible intervals: annual lapse risk '+range(a.conditional[y])+'; cumulative lapse-free probability '+range(a.survival[y])+'.';
  el('survivalCurve').innerHTML='<table><thead><tr><th>Through year</th><th>Lapse-free probability</th><th>90% interval</th></tr></thead><tbody>'+a.survival.map((q,i)=>'<tr><td>'+(i+1)+'</td><td>'+pct(q[1])+'</td><td>'+range(q)+'</td></tr>').join('')+'</tbody></table>';
  el('lapseFit').textContent='Simulation check only: '+d.policies.toLocaleString()+' fictitious policies across '+d.plans+' plan IDs. Across all plan-year endpoints, median survival estimates differed from the generating probabilities by '+d.recovery_mae_pp+' percentage points on average; '+d.recovery_coverage+'% of generating values fell in the 90% intervals. This is one simulated dataset, not validation against customers.';
}
for(const id of ['cohort','horizon']) el(id).addEventListener('change',renderSurvival);
function renderPool(){
  if(!applied) return;
  const {p,k,age}=applied, mode=el('scenario').value;
  const [med,lo,hi]=p.bayes[k][mode].map(v=>v[age-18]);
  const known=mode==='three' && db.bayes.anchors.includes(age);
  el('applied').textContent=p.name+' · '+el('profile').textContent;
  el('medlabel').textContent=known?'Supplied rate / year':'Predicted median / year';
  el('poolmed').textContent=money(med);
  el('rangeLabel').textContent=known?'Supplied age':'90% predictive interval';
  el('poolrange').textContent=known?'Observed, not predicted':money(lo)+' to '+money(hi);
}
el('scenario').addEventListener('change',renderPool);
function chart(actual, fit, age) {
  const W=640, left=48, right=616, top=13, bottom=127;
  const ymax=Math.ceil(Math.max(...actual,...fit)/3000)*3000;
  const x=i=>left+i*(right-left)/46, y=v=>bottom-v*(bottom-top)/ymax;
  const path=vs=>vs.map((v,i)=>(i?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' ');
  let svg='<title>Annual premiums across ages 18 through 64 for the selected profile</title>';
  for (let j=0;j<=3;j++) {
    const v=ymax*j/3;
    svg+='<path stroke="#dfe8df" d="M'+left+' '+y(v)+'H'+right+'"/><text x="40" y="'+(y(v)+4)+'" text-anchor="end">'+(v?v/1000+'k':'0')+'</text>';
  }
  for(const a of [18,25,35,45,55,64]) svg+='<text x="'+x(a-18)+'" y="152" text-anchor="middle">'+a+'</text>';
  const i=age-18;
  svg+='<path d="'+path(actual)+' L'+right+' '+bottom+' H'+left+'Z" fill="#197c6510"/><path d="'+path(actual)+'" stroke="#167968" fill="none" stroke-width="3"/><path d="'+path(fit)+'" stroke="#aa6825" fill="none" stroke-width="1.8" stroke-dasharray="4 4"/><path d="M'+x(i)+' '+top+'V'+bottom+'" stroke="#748981" stroke-dasharray="3 4"/><circle cx="'+x(i)+'" cy="'+y(actual[i])+'" r="5" fill="#167968" stroke="white" stroke-width="2"/>';
  el('chart').innerHTML='<g font-family="Arial,sans-serif" font-size="13" fill="#536961">'+svg+'</g>';
}
function selected() {return db.plans.find(p=>p.id===el('plan').value)||db.plans[0]}
function validAge() {
  const a=el('age').valueAsNumber;
  return Number.isInteger(a)&&a>=18&&a<=64?a:null;
}
function render() {
  const age=validAge();
  if(age===null){el('status').textContent='Age must be a whole number from 18 to 64.';return;}
  const p=selected(), sex=form.elements.sex.value, smoke=form.elements.smoke.value, k='S'+sex+smoke;
  const i=age-18, rate=p.rates[k][i];
  el('name').textContent=p.name;
  el('price').textContent=money(rate);
  el('monthly').textContent=money(rate/12);
  el('estimate').textContent=money(p.fitted[k][i]);
  el('profile').textContent=['Age '+age,sex==='F'?'Female':'Male',smoke==='N'?'Non-smoker':'Smoker'].join('  ·  ');
  el('sheet').href=p.doc;
  el('sheet').textContent='View schedule effective '+p.date.slice(0,4)+'-'+p.date.slice(4,6)+'-'+p.date.slice(6)+' ↗';
  el('status').textContent='Calculated on this device. No profile is saved.';
  chart(p.rates[k],p.fitted[k],age);
  applied={p,k,age};renderPool();
}
form.addEventListener('submit',e=>{e.preventDefault();render()});
form.addEventListener('input',()=>{el('status').textContent='Inputs changed. Calculate to update the result.'});
el('plan').addEventListener('change',()=>{el('provider').textContent=selected().company});
async function start(){
  const response=await fetch('rates.json');
  if(!response.ok) throw Error();
  db=await response.json();
  for (const p of [...db.plans].sort((a,b)=>a.name.localeCompare(b.name))) {
    const duplicate=db.plans.filter(q=>q.name===p.name).length>1;
    el('plan').add(new Option(p.name+(duplicate?' · '+p.id.split('-')[0]:''),p.id));
  }
  el('plan').value='S00023-01-000-03';
  el('provider').textContent=selected().company;
  let rows='';
  for(const [key,title] of [['linear','Linear interpolation'],['spline','Log-premium spline'],['median','Plan/profile median']]){
    const m=db.metrics[key];
    rows+='<tr><td>'+title+'</td><td>'+money(m.mae)+'</td><td>'+money(m.rmse)+'</td><td>'+m.mape+'%</td></tr>';
  }
  el('metrics').innerHTML='<table><thead><tr><th>Method</th><th>Mean abs. error</th><th>RMSE</th><th>Mean abs. %</th></tr></thead><tbody>'+rows+'</tbody></table>';
  el('method').innerHTML='<p>'+db.plans.length+' plan IDs × 47 ages × four schedule categories = '+db.cells.toLocaleString()+' prices. Ages 30–32, 45–47 and 58–60 were withheld across all plans and profiles ('+db.tests+' prices). Separate age bands selected the spline knot spacing: '+db.spacing+' years. Linear interpolation joins neighbouring observed ages; the median ignores age within a plan and profile.</p><p>These errors measure reconstruction of missing ages for known products. They do not measure error on future rate revisions, unseen products, insurance claims or individual underwritten offers. Coverage is restricted to adult, attained-age, HKD standalone schedules with complete data and an unflagged directory entry.</p>';
  const b=db.bayes;
  const methods=[['zero','Peers only','Bayesian'],['peer','Peers only','Peer median'],['three','Three rates','Bayesian'],['scaledPeer','Three rates','Rescaled peer median'],['interpolation','Three rates','Plan-only interpolation']];
  el('poolbench').innerHTML='<p>Hold out one of '+b.families+' distinct schedules at a time. Compare all methods on the same '+b.cells.toLocaleString()+' non-anchor cells. Exact duplicate schedules count once.</p><table><thead><tr><th>Evidence</th><th>Method</th><th>Annual MAE</th></tr></thead><tbody>'+methods.map(([id,n,title])=>'<tr><td>'+n+'</td><td>'+title+'</td><td>'+money(b.mae[id])+'</td></tr>').join('')+'</tbody></table><p>Observed coverage of the nominal 90% intervals: '+b.coverage.zero+'% with peers only; '+b.coverage.three+'% with three rates. These are pointwise intervals tested on this snapshot, not guarantees.</p>';
  render();renderSurvival();el('submit').disabled=false;
}
start().catch(()=>{el('status').textContent='Schedules could not load. Reload the page to try again.'});
