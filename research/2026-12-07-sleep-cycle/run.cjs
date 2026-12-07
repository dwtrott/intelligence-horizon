function study(raw){
 const data=raw.trim().split(/\r?\n/).slice(1).map(l=>{const a=l.split(",").map(Number);return {x:a.slice(0,13),y:a[13]}});
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length, rng=s=>()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296), pick=(a,r)=>a[Math.floor(r()*a.length)], shuffle=(a,r)=>{a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
 const methods=["dense","static","random","gradient","noReplay"],results=[];
 if(data.length!==178||data.some(a=>a.x.length!==13||!Number.isInteger(a.y)||a.y<0||a.y>2||a.x.some(v=>!Number.isFinite(v))))throw Error("input");
 for(let seed=1;seed<=30;seed++){
  const r=rng(seed*1009), train=[],test=[];
  for(let c=0;c<3;c++){const ids=shuffle(data.map((a,i)=>a.y===c?i:-1).filter(i=>i>=0),r),n=Math.floor(ids.length/4);test.push(...ids.slice(0,n));train.push(...ids.slice(n))}
  if(train.some(i=>test.includes(i)))throw Error("split overlap");
  const mu=Array.from({length:13},(_,j)=>mean(train.map(i=>data[i].x[j]))),sd=mu.map((v,j)=>Math.sqrt(mean(train.map(i=>(data[i].x[j]-v)**2)))||1);
  const X=data.map(a=>a.x.map((v,j)=>(v-mu[j])/sd[j])),Y=data.map(a=>a.y),groups=Array.from({length:3},(_,c)=>train.filter(i=>Y[i]===c)),order=shuffle([0,1,2],r),initial=shuffle(Array.from({length:13},(_,i)=>i),r).slice(0,6).sort((a,b)=>a-b);
  const phases=order.map((c,t)=>{const seen=order.slice(0,t+1),sample=()=>pick(groups[pick(seen,r)],r);return {c,seen,wake:Array.from({length:40},()=>pick(groups[c],r)),probe:Array.from({length:12},sample),sleep:Array.from({length:40},sample),noReplay:Array.from({length:40},()=>pick(groups[c],r))}});
  const arm={};
  for(const k of methods){
   const rr=rng(seed*9301+71),W=Array.from({length:3},()=>Array(13).fill(0)),b=Array(3).fill(0),all=Array.from({length:13},(_,j)=>j);let active=k==="dense"?all.slice():initial.slice(),mac=0;
   function prob(i,mask){const z=b.map((v,c)=>v+mask.reduce((s,j)=>s+W[c][j]*X[i][j],0)),m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),sum=e.reduce((s,v)=>s+v,0);return e.map(v=>v/sum)}
   function step(i){const p=prob(i,active);for(let c=0;c<3;c++){const e=p[c]-(Y[i]===c?1:0);b[c]-=.05*e;for(const j of active)W[c][j]-=.05*(e*X[i][j]+.001*W[c][j])}mac+=6*active.length}
   function measure(seen){const byClass=Array.from({length:3},(_,c)=>mean(test.filter(i=>Y[i]===c).map(i=>{const p=prob(i,active);return +(p.indexOf(Math.max(...p))===c)}))),log=mean(test.map(i=>-Math.log(prob(i,active)[Y[i]])));return {seen:mean(seen.map(c=>byClass[c])),balanced:mean(byClass),byClass,log}}
   const trace=[];
   for(const ph of phases){
    ph.wake.forEach(step);const pre=measure(ph.seen);
    const G=Array.from({length:3},()=>Array(13).fill(0));for(const i of ph.probe){const p=prob(i,all);for(let c=0;c<3;c++)for(let j=0;j<13;j++)G[c][j]+=(p[c]-(Y[i]===c?1:0))*X[i][j]/ph.probe.length;mac+=78}
    let drop=[],grow=[];
    if(["random","gradient","noReplay"].includes(k)){
     const mag=(M,j)=>M.reduce((s,v)=>s+v[j]**2,0),inactive=all.filter(j=>!active.includes(j));drop=active.slice().sort((i,j)=>mag(W,i)-mag(W,j)||i-j).slice(0,2);grow=k==="random"?shuffle(inactive,rr).slice(0,2):inactive.sort((i,j)=>mag(G,j)-mag(G,i)||i-j).slice(0,2);active=active.filter(j=>!drop.includes(j)).concat(grow).sort((i,j)=>i-j);for(const j of drop.concat(grow))for(let c=0;c<3;c++)W[c][j]=0;
    }
    (k==="noReplay"?ph.noReplay:ph.sleep).forEach(step);trace.push({class:ph.c,pre,post:measure(ph.seen),active:active.slice(),drop,grow,mac});
   }
   arm[k]={trace,parameters:3*active.length+3,inferenceMAC:3*active.length,trainingMAC:mac};
  }
  results.push({seed,train,test,order,initial,arm})
 }
 const summary=Object.fromEntries(methods.map(k=>[k,{phase:[0,1,2].map(t=>({pre:mean(results.map(r=>r.arm[k].trace[t].pre.seen)),post:mean(results.map(r=>r.arm[k].trace[t].post.seen)),balanced:mean(results.map(r=>r.arm[k].trace[t].post.balanced))})),accuracy:mean(results.map(r=>r.arm[k].trace[2].post.balanced)),log:mean(results.map(r=>r.arm[k].trace[2].post.log)),parameters:results[0].arm[k].parameters,inferenceMAC:results[0].arm[k].inferenceMAC,trainingMAC:results[0].arm[k].trainingMAC}]));
 const bootrng=rng(9122026), contrasts={};for(const k of methods.filter(k=>k!=="gradient")){const d=results.map(r=>r.arm.gradient.trace[2].post.balanced-r.arm[k].trace[2].post.balanced),boot=Array.from({length:4000},()=>mean(d.map(()=>pick(d,bootrng)))).sort((a,b)=>a-b);contrasts[k]={difference:mean(d),wins:d.filter(v=>v>0).length,ties:d.filter(v=>v===0).length,bootstrap:[boot[100],boot[3899]]}}
 const cycles=[];for(let j=0;j<=100;j++){const k=.5+j*.01,pts=[];let x=.03;for(let t=0;t<=40;t++){pts.push(x);x=Math.tanh(k*Math.tanh(k*Math.tanh(k*x)))}cycles.push({k,forward:k**3,reverse:0,points:pts})}
 return {summary,contrasts,results,cycles};
}
function plot(r){let s='<svg xmlns="http://www.w3.org/2000/svg" width="980" height="620" viewBox="0 0 980 620"><rect width="980" height="620" fill="white"/><g font-family="Arial,sans-serif" fill="#263238"><text x="30" y="32" font-size="22" font-weight="bold">Sleep-cycle pilot: reorganization versus replay</text><text x="30" y="54" font-size="13">UCI Wine, 30 repeated stratified splits; constructed return-map example (right)</text>';
 const colors={dense:"#555555",static:"#0072b2",random:"#cc79a7",gradient:"#009e73",noReplay:"#d55e00"};
 const keys=Object.keys(r.summary);
 s+='<text x="30" y="92" font-size="16" font-weight="bold">Final held-out balanced accuracy</text>';keys.forEach((k,i)=>{const y=110+i*38,v=r.summary[k].accuracy;s+=`<text x="30" y="${y+15}" font-size="13">${k}</text><rect x="110" y="${y}" width="${300*v}" height="21" fill="${colors[k]}"/><text x="${118+300*v}" y="${y+15}" font-size="13">${(100*v).toFixed(2)}%</text>`});
 s+='<text x="510" y="92" font-size="16" font-weight="bold">Cycle multipliers (constructed)</text>';
 for(let j=0;j<=3;j++){const y=300-j*55;s+=`<line x1="535" x2="940" y1="${y}" y2="${y}" stroke="#ddd"/><text x="525" y="${y+4}" font-size="11" text-anchor="end">${j}</text>`}
 s+='<line x1="535" x2="940" y1="245" y2="245" stroke="#777" stroke-dasharray="5 4"/><path d="M'+r.cycles.map(a=>`${535+(a.k-.5)*405},${300-a.forward*55}`).join(" L")+'" stroke="#0072b2" stroke-width="2.5" fill="none"/><line x1="535" x2="940" y1="300" y2="300" stroke="#d55e00" stroke-width="3"/><text x="540" y="325" font-size="11">k=0.5</text><text x="720" y="325" font-size="11">k=1</text><text x="905" y="325" font-size="11">k=1.5</text><text x="540" y="345" fill="#0072b2" font-size="12">Feedback order: k³</text><text x="730" y="345" fill="#d55e00" font-size="12">Reverse order: 0</text>';
 s+='<text x="30" y="390" font-size="16" font-weight="bold">Phase-wise seen-class balanced accuracy after replay</text>';
 for(let j=0;j<=4;j++){const y=575-j*40;s+=`<line x1="75" x2="460" y1="${y}" y2="${y}" stroke="#ddd"/><text x="65" y="${y+4}" text-anchor="end" font-size="11">${j*25}%</text>`}
 keys.forEach((k,i)=>{s+=`<path d="M${r.summary[k].phase.map((a,t)=>`${80+t*180},${575-a.post*160}`).join(" L")}" fill="none" stroke="${colors[k]}" stroke-width="2.4"/><text x="500" y="${425+i*25}" fill="${colors[k]}" font-size="12">${k}: ${(r.summary[k].accuracy*100).toFixed(2)}% final; ${r.summary[k].trainingMAC} training MAC proxy</text>`});s+='<text x="80" y="596" font-size="12">Phase 1</text><text x="260" y="596" font-size="12">Phase 2</text><text x="440" y="596" font-size="12">Phase 3</text></g></svg>';return s}
module.exports={study,plot};
if(require.main===module){const fs=require('node:fs');const r=study(fs.readFileSync(process.argv[2]||'input.csv','utf8'));fs.writeFileSync('results.json',JSON.stringify(r,null,2)+'\n');fs.writeFileSync('summary.svg',plot(r));}
