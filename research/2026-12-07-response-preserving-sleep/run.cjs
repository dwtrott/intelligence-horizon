function study(raw, mutate=false){
 const D=30,K=8, data=raw.trim().split(/\r?\n/).slice(1).map(l=>{const a=l.split(",").map(Number);return {x:a.slice(0,D),y:a[D]}});
 if(data.length!==569||data.some(r=>r.x.length!==D||r.x.some(v=>!Number.isFinite(v))||![0,1].includes(r.y)))throw Error("bad input");
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length, dot=(a,b)=>a.reduce((s,v,j)=>s+v*b[j],0), rng=s=>()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296), pick=(a,r)=>a[Math.floor(r()*a.length)], shuffle=(a,r)=>{a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
 const all=Array.from({length:D},(_,j)=>j),methods=["dense","static","random","magnitude","response"], results=[];
 function solve(A,b){const n=b.length,M=A.map((r,i)=>r.concat(b[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[p][i]))p=j;[M[i],M[p]]=[M[p],M[i]];const d=M[i][i];if(Math.abs(d)<1e-12)throw Error("singular");for(let j=i;j<=n;j++)M[i][j]/=d;for(let k=0;k<n;k++)if(k!==i){const f=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=f*M[i][j]}}return M.map(r=>r[n])}
 for(let seed=1;seed<=30;seed++){
  const r=rng(seed*1009),a=[],b=[],test=[];for(let c=0;c<2;c++){const ids=shuffle(data.map((v,i)=>v.y===c?i:-1).filter(i=>i>=0),r),n=Math.floor(ids.length/4),m=Math.floor((ids.length-n)/2);test.push(...ids.slice(0,n));a.push(...ids.slice(n,n+m));b.push(...ids.slice(n+m))}
  if(new Set(a.concat(b,test)).size!==data.length)throw Error("split overlap");
  const mu=all.map(j=>mean(a.map(i=>data[i].x[j]))),sd=mu.map((v,j)=>Math.sqrt(mean(a.map(i=>(data[i].x[j]-v)**2)))||1),X=data.map(v=>v.x.map((x,j)=>(x-mu[j])/sd[j])),Y=data.map(v=>v.y);
  if(mutate)for(const i of test)X[i]=X[i].map((v,j)=>-2*v+1+j/30);
  const seq=(ids,n)=>{const by=[0,1].map(c=>ids.filter(i=>Y[i]===c));return Array.from({length:n},(_,i)=>pick(by[i%2],r))};
  const wake=seq(a,240),next=seq(b,120),replay=seq(a.concat(b),120),random=shuffle(all,r).slice(0,K).sort((i,j)=>i-j);
  function init(mask){return {w:Array(D).fill(0),bias:0,mask:mask.slice()}}
  function score(m,i){return m.bias+m.mask.reduce((s,j)=>s+m.w[j]*X[i][j],0)}
  function train(m,seq){for(const i of seq){const z=score(m,i),p=1/(1+Math.exp(-z)),e=p-Y[i];m.bias-=.03*e;for(const j of m.mask)m.w[j]-=.03*(e*X[i][j]+.001*m.w[j])}}
  function measure(m){const recall=[0,1].map(c=>mean(test.filter(i=>Y[i]===c).map(i=>+((score(m,i)>=0?1:0)===c))));return {balanced:mean(recall),recall,log:mean(test.map(i=>{const z=score(m,i);return Math.max(0,z)-Y[i]*z+Math.log1p(Math.exp(-Math.abs(z))) }))}}
  const teacher=init(all);train(teacher,wake);const target=a.map(i=>dot(teacher.w,X[i])),gram=all.map(j=>all.map(k=>mean(a.map(i=>X[i][j]*X[i][k]))+(j===k?.01:0))),rhs=all.map(j=>mean(a.map((i,t)=>X[i][j]*target[t])));
  function fit(mask){const coeff=solve(mask.map(j=>mask.map(k=>gram[j][k])),mask.map(j=>rhs[j]));return {coeff,gain:dot(coeff,mask.map(j=>rhs[j]))}}
  const response=[];for(let t=0;t<K;t++){let best=-1,value=-Infinity;for(const j of all.filter(j=>!response.includes(j))){const g=fit(response.concat(j)).gain;if(g>value){value=g;best=j}}response.push(best)}
  response.sort((i,j)=>i-j);const magnitude=all.slice().sort((i,j)=>Math.abs(teacher.w[j])-Math.abs(teacher.w[i])||i-j).slice(0,K).sort((i,j)=>i-j);
  function refit(mask){const m=init(mask),f=fit(mask);mask.forEach((j,t)=>m.w[j]=f.coeff[t]);m.bias=teacher.bias;return m}
  const models={dense:{w:teacher.w.slice(),bias:teacher.bias,mask:all.slice()},static:init(random),random:refit(random),magnitude:refit(magnitude),response:refit(response)};train(models.static,wake);
  const arm={};for(const k of methods){const m=models[k],post=measure(m),rmse=Math.sqrt(mean(test.map(i=>(dot(m.w,X[i])-dot(teacher.w,X[i]))**2))),sleepState={w:m.w.slice(),bias:m.bias,mask:m.mask.slice()};train(m,next);const afterB=measure(m);train(m,replay);arm[k]={post,rmse,afterB,final:measure(m),sleepState,finalState:m,parameters:m.mask.length+1,inferenceMAC:m.mask.length,sgdMACProxy:2*(k==="static"?K:D)*240+2*m.mask.length*240};}
  results.push({seed,a,b,test,arm})
 }
 const summary=Object.fromEntries(methods.map(k=>[k,{post:mean(results.map(r=>r.arm[k].post.balanced)),rmse:mean(results.map(r=>r.arm[k].rmse)),afterB:mean(results.map(r=>r.arm[k].afterB.balanced)),final:mean(results.map(r=>r.arm[k].final.balanced)),log:mean(results.map(r=>r.arm[k].final.log)),recall:[0,1].map(c=>mean(results.map(r=>r.arm[k].final.recall[c]))),parameters:results[0].arm[k].parameters,inferenceMAC:results[0].arm[k].inferenceMAC,sgdMACProxy:results[0].arm[k].sgdMACProxy}]));
 const bootrng=rng(12122026),contrasts={};for(const k of methods.filter(k=>k!=="response")){contrasts[k]={};for(const metric of ["final","log","rmse"]){const d=results.map(r=>metric==="final"?r.arm.response.final.balanced-r.arm[k].final.balanced:metric==="log"?r.arm[k].final.log-r.arm.response.final.log:r.arm[k].rmse-r.arm.response.rmse),boot=Array.from({length:4000},()=>mean(d.map(()=>pick(d,bootrng)))).sort((a,b)=>a-b);contrasts[k][metric]={difference:mean(d),wins:d.filter(v=>v>0).length,range:[boot[100],boot[3899]]}}}
 return {summary,contrasts,results};
}
function plot(r){const names=["dense","static","random","magnitude","response"],colors=["#555555","#9099a5","#cc79a7","#d55e00","#0072b2"];let s='<svg xmlns="http://www.w3.org/2000/svg" width="900" height="440" viewBox="0 0 900 440"><rect width="900" height="440" fill="white"/><g font-family="Arial,sans-serif" fill="#263238"><text x="25" y="32" font-size="22" font-weight="bold">Response-preserving sleep projection</text><text x="25" y="55" font-size="13">WDBC archive; 30 repeated stratified splits; classifier-only pilot</text><text x="25" y="92" font-size="16" font-weight="bold">Final balanced accuracy (0–100%)</text><text x="470" y="92" font-size="16" font-weight="bold">Post-sleep signed logit response RMSE</text>';
const max=Math.max(...names.map(k=>r.summary[k].rmse))*1.12;
names.forEach((k,i)=>{const y=115+50*i,a=r.summary[k];s+=`<text x="25" y="${y+15}" font-size="12">${k}</text><rect x="110" y="${y}" width="${a.final*280}" height="22" fill="${colors[i]}"/><text x="${118+a.final*280}" y="${y+15}" font-size="12">${(100*a.final).toFixed(2)}%</text><text x="470" y="${y+15}" font-size="12">${k}</text><rect x="555" y="${y}" width="${a.rmse/max*260}" height="22" fill="${colors[i]}"/><text x="${563+a.rmse/max*260}" y="${y+15}" font-size="12">${a.rmse.toFixed(3)}</text>`});
return s+'<text x="25" y="390" font-size="12">Dense width 30; sparse width 8. All teacher-projected arms use identical ridge refit and replay schedules.</text><text x="25" y="409" font-size="12">No clinical conclusions or measured inference latency; split averages are descriptive.</text></g></svg>'}
module.exports={study,plot};
if(require.main===module){const fs=require("node:fs"),r=study(fs.readFileSync(process.argv[2]||"input.csv","utf8"));fs.writeFileSync("results.json",JSON.stringify(r,null,2)+"\n");fs.writeFileSync("summary.svg",plot(r));}
