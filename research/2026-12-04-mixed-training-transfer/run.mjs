function run(raw){
 const arms={"math-only":1,"nli-only":0,"mixed-1-1":.5,"mixed-3-1":.75,"mixed-7-1":.875,"mixed-15-1":.9375}, names=Object.keys(arms), targets=["math","nli"];
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length, clip=x=>Math.max(1e-6,Math.min(1-1e-6,x)), logit=x=>Math.log(clip(x)/(1-clip(x))), sig=x=>1/(1+Math.exp(-x)), ll=(y,p)=>-y*Math.log(clip(p))-(1-y)*Math.log(1-clip(p));
 const panel={},coverage=[];
 for(const arm of names){
  const sets=targets.map(t=>{let a=raw.find(d=>d.arm===arm&&d.target===t).content.trim().split(/\r?\n/);if(a.shift()!=="Wall time,Step,Value")throw Error("header");let m=new Map();for(const line of a){let [wall,s,v]=line.split(",").map(Number);if(!Number.isFinite(wall)||!Number.isInteger(s)||!Number.isFinite(v)||v<0||v>1||m.has(s))throw Error("bad CSV");m.set(s,v)}return m});
  panel[arm]=[...sets[0].keys()].filter(s=>sets[1].has(s)).sort((a,b)=>a-b).map(s=>({s,math:sets[0].get(s),nli:sets[1].get(s)}));
  coverage.push({arm,math:sets[0].size,nli:sets[1].size,matched:panel[arm].length,first:panel[arm][0].s,last:panel[arm].at(-1).s});
 }
 const end=Math.min(...coverage.map(d=>d.last)),cut=end/2;
 function pairs(p){return names.flatMap(arm=>p[arm].slice(0,-1).map((o,i)=>({arm,m:arms[arm],o,d:p[arm][i+1]})))}
 const all=pairs(panel),pred=[],audit=[];
 const mod=["persistence","historical","null","additive","interaction"], reg=mod.slice(2);
 function feat(r,t,k){let s=r.o.s/end,g=(r.d.s-r.o.s)/end,m=r.m,y=r.o[t],z=r.o[t==="math"?"nli":"math"];let a=[s,s*s,g,m,m*m,s*m,y,y*y];if(k!=="null")a.push(z);if(k==="interaction")a.push(y*z,z*m,z*s);return a}
 function solve(A,b){let M=A.map((r,i)=>[...r,b[i]]),n=b.length;for(let i=0;i<n;i++){let j=i;for(let k=i+1;k<n;k++)if(Math.abs(M[k][i])>Math.abs(M[j][i]))j=k;[M[i],M[j]]=[M[j],M[i]];let z=M[i][i];if(Math.abs(z)<1e-12)throw Error("singular");M[i]=M[i].map(x=>x/z);for(let k=0;k<n;k++)if(k!==i){let a=M[k][i];M[k]=M[k].map((x,l)=>x-a*M[i][l])}}return M.map(r=>r[n])}
 function fit(rows,t,k){let hist=mean(rows.map(r=>r.d[t]));if(k==="persistence")return r=>clip(r.o[t]);if(k==="historical")return r=>clip(hist);
 let X=rows.map(r=>feat(r,t,k)),mu=X[0].map((_,j)=>mean(X.map(x=>x[j]))),sd=mu.map((m,j)=>Math.sqrt(mean(X.map(x=>(x[j]-m)**2)))||1);
 let std=x=>[1,...x.map((v,j)=>(v-mu[j])/sd[j])];X=X.map(std);let n=X[0].length;
 let A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>X.reduce((s,x)=>s+x[i]*x[j],0)+(i===j&&i!==0?1:0))),b=Array.from({length:n},(_,i)=>X.reduce((s,x,j)=>s+x[i]*logit(rows[j].d[t]),0)),w=solve(A,b);
 return r=>clip(sig(std(feat(r,t,k)).reduce((s,x,i)=>s+x*w[i],0)));
 }
 const event=(t,y,o)=>t==="math"?y-o>=.02:o-y>=.05;
 const mutated=Object.fromEntries(names.map(a=>[a,panel[a].map(r=>r.s>cut?{s:r.s,math:1-r.math,nli:1-r.nli}:r)]));
 const ma=pairs(mutated);
 for(const a of names) for(const t of targets){
 let train=all.filter(r=>r.arm!==a&&r.d.s<=cut),test=all.filter(r=>r.arm===a&&r.o.s>=cut&&r.d.s<=end),mt=ma.filter(r=>r.arm!==a&&r.d.s<=cut);
 if(!train.length||!test.length){audit.push({a,t,train:train.length,test:test.length,skipped:true});continue}
 const fs=Object.fromEntries(mod.map(k=>[k,fit(train,t,k)])),ms=Object.fromEntries(mod.map(k=>[k,fit(mt,t,k)]));
 const residuals=Object.fromEntries(mod.map(k=>[k,train.map(r=>r.d[t]-fs[k](r))]));
 const prev=(1+train.filter(r=>event(t,r.d[t],r.o[t])).length)/(train.length+2);
 let discrepancy=0;
 for(const r of test){
 let p={},ep={prevalence:prev};for(const k of mod){p[k]=fs[k](r);discrepancy=Math.max(discrepancy,Math.abs(p[k]-ms[k](r)));ep[k]=(1+residuals[k].filter(e=>event(t,Math.max(0,Math.min(1,p[k]+e)),r.o[t])).length)/(train.length+2);}
 pred.push({arm:a,target:t,origin:r.o.s,dest:r.d.s,current:r.o[t],other:r.o[t==="math"?"nli":"math"],actual:r.d[t],event:event(t,r.d[t],r.o[t]),p,ep});
 }
 audit.push({a,t,train:train.length,test:test.length,discrepancy});
 }
 const score=(rows,eventMode=false)=>Object.fromEntries((eventMode?[...mod,"prevalence"]:mod).map(k=>{let p=r=>eventMode?r.ep[k]:r.p[k],y=r=>eventMode?+r.event:r.actual;return [k,{logloss:mean(rows.map(r=>ll(y(r),p(r)))),brier:mean(rows.map(r=>(y(r)-p(r))**2))}]}));
 let state=241204;const rng=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/2**32};
 const summaries={};
 for(const t of targets){let rows=pred.filter(r=>r.target===t);if(!rows.length)continue;
 let by=names.filter(a=>rows.some(r=>r.arm===a)).map(a=>{let d=rows.filter(r=>r.arm===a);return {arm:a,n:d.length,events:d.filter(r=>r.event).length,accuracy:score(d),event:score(d,true)}});
 let contrasts={};for(const mode of ["accuracy","event"])for(const k of ["null","additive","persistence","historical"]){let v=by.map(r=>r[mode][k].logloss-r[mode].interaction.logloss),boot=Array.from({length:10000},()=>mean(v.map(()=>v[Math.floor(rng()*v.length)]))).sort((a,b)=>a-b);contrasts[mode+"_"+k]={mean:mean(v),lo:boot[249],hi:boot[9749],positive:v.filter(x=>x>0).length,clusters:v.length}}
 summaries[t]={n:rows.length,events:rows.filter(r=>r.event).length,accuracy:score(rows),event:score(rows,true),by,contrasts};
 }
 return {end,cut,coverage,panel,pred,audit,summaries};
}
function plot(r){
 let W=840,H=520, colors=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#555555"],names=Object.keys(r.panel),svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#222"><text x="420" y="28" font-size="19" text-anchor="middle">Mixed-curriculum training: actual matched checkpoint trajectories</text>`;
 for(const [i,t] of ["math","nli"].entries()){let x0=60+410*i,y0=385,w=330,h=305,maxStep=Math.max(...r.coverage.map(x=>x.last));svg+=`<text x="${x0+w/2}" y="58" text-anchor="middle" font-size="15">${t.toUpperCase()} accuracy</text>`;
 for(let j=0;j<=5;j++){let y=y0-h*j/5;svg+=`<line x1="${x0}" x2="${x0+w}" y1="${y}" y2="${y}" stroke="#ddd"/><text x="${x0-7}" y="${y+4}" text-anchor="end" font-size="11">${j*20}%</text>`}
 for(let j=0;j<=4;j++){let x=x0+w*j/4;svg+=`<text x="${x}" y="${y0+18}" text-anchor="middle" font-size="11">${Math.round(maxStep*j/4)}</text>`}
 svg+=`<line x1="${x0+w*r.cut/maxStep}" x2="${x0+w*r.cut/maxStep}" y1="${y0-h}" y2="${y0}" stroke="#999" stroke-dasharray="4 4"/><text x="${x0+w/2}" y="${y0+39}" text-anchor="middle" font-size="12">Training step</text>`;
 for(const [j,a] of names.entries()){let points=r.panel[a].map(d=>[x0+w*d.s/maxStep,y0-h*d[t]]);svg+=`<polyline points="${points.map(p=>p.join(",")).join(" ")}" fill="none" stroke="${colors[j]}" stroke-width="2"/>`+points.map(p=>`<circle cx="${p[0]}" cy="${p[1]}" r="2.8" fill="${colors[j]}"/>`).join("")}
 }
 for(const [j,a] of names.entries()){let x=60+(j%3)*260,y=456+Math.floor(j/3)*24;svg+=`<line x1="${x}" x2="${x+24}" y1="${y}" y2="${y}" stroke="${colors[j]}" stroke-width="3"/><text x="${x+30}" y="${y+4}" font-size="12">${a}</text>`}
 return svg+"</g></svg>";
}
import {readFileSync,writeFileSync} from 'node:fs';
const data=JSON.parse(readFileSync(new URL('input.json',import.meta.url),'utf8'));
const result=run(data.raw);writeFileSync(new URL('results.json',import.meta.url),JSON.stringify(result,null,2)+'\n');writeFileSync(new URL('trajectories.svg',import.meta.url),plot(result));
