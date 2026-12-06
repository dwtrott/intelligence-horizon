'use strict';
function run(rows){
 const sizes=['160m','410m','2.8b'], tasks=['arc_easy','arc_challenge','piqa','sciq','winogrande','lambada_openai'], methods=['persistence','historical','common','additive','mixed'], grid=[.1,1,10,100], mean=a=>a.reduce((s,x)=>s+x,0)/a.length,clip=x=>Math.max(-1,Math.min(1,x)),logsize=s=>Math.log({'160m':160,'410m':410,'2.8b':2800}[s]);
 const T=[];
 for(const size of sizes){
  const a=rows.filter(r=>r.size===size&&r.corpus==='ordinary').sort((a,b)=>a.step-b.step),b=rows.filter(r=>r.size===size&&r.corpus==='dedup').sort((a,b)=>a.step-b.step);
  if(a.length!==7||b.length!==7||a.some((r,i)=>r.step!==13000+20000*i||r.step!==b[i].step||r.values.length!==6||b[i].values.length!==6||[...r.values,...b[i].values].some(v=>!Number.isFinite(v)||v<0||v>1)))throw Error('bad matched archive');
  const d=a.map((r,i)=>r.values.map((v,j)=>b[i].values[j]-v)),m=a.map((r,i)=>r.values.map((v,j)=>(b[i].values[j]+v)/2));
  for(let i=0;i<6;i++)T.push({size,step:a[i].step,end:a[i+1].step,d:d[i],m:m[i],y:d[i+1]});
 }
 function features(r,j,method){
  const t=r.step/143000,x=r.d[j],z=r.m[j],f=[t,t*t,logsize(r.size),x,z,x*x,z*z,x*z,t*x,t*z];
  if(method!=='common')for(let k=0;k<6;k++)if(k!==j)f.push(r.d[k],r.m[k]);
  if(method==='mixed'){const u=[...r.d,...r.m];for(let k=0;k<u.length;k++)for(let l=k+1;l<u.length;l++)f.push(u[k]*u[l]);}
  return f;
 }
 function solve(A,b){
  A=A.map((r,i)=>[...r,b[i]]);const n=b.length;
  for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[k][i]))k=j;[A[i],A[k]]=[A[k],A[i]];const d=A[i][i];if(Math.abs(d)<1e-12)throw Error('singular');for(let l=i;l<=n;l++)A[i][l]/=d;for(let j=0;j<n;j++)if(j!==i){const z=A[j][i];for(let l=i;l<=n;l++)A[j][l]-=z*A[i][l];}}
  return A.map(r=>r[n]);
 }
 function fit(train,j,method,alpha){
  const y=train.map(r=>r.y[j]-r.d[j]),ym=mean(y);
  if(method==='persistence')return r=>r.d[j];
  if(method==='historical')return r=>clip(r.d[j]+ym);
  const X=train.map(r=>features(r,j,method)),p=X[0].length,mu=Array.from({length:p},(_,k)=>mean(X.map(r=>r[k]))),sd=mu.map((v,k)=>Math.sqrt(mean(X.map(r=>(r[k]-v)**2)))||1),std=r=>r.map((v,k)=>(v-mu[k])/sd[k]),Z=X.map(std);
  const dot=(a,b)=>a.reduce((s,v,k)=>s+v*b[k],0);
  const A=Z.map((r,i)=>Z.map((q,k)=>dot(r,q)+(k===i?alpha:0))),beta=solve(A,y.map(v=>v-ym));
  return r=>clip(r.d[j]+ym+dot(beta,Z.map(q=>dot(q,std(features(r,j,method))))));
 }
 function forecast(mutate){
  const f=[],penalties=[];
  for(const size of sizes){const train=T.filter(r=>r.size!==size&&r.end<=73000),test=T.filter(r=>r.size===size&&r.end>=93000).map(r=>mutate?{...r,y:r.y.map(v=>v+.123)}:r),inner=sizes.filter(s=>s!==size);
   for(let j=0;j<6;j++)for(const method of methods){
    const residuals=alpha=>inner.flatMap(s=>{const a=train.filter(r=>r.size!==s&&r.end<=53000),v=train.filter(r=>r.size===s&&r.end===73000),p=fit(a,j,method,alpha);return v.map(r=>r.y[j]-p(r));});
    const candidates=(['persistence','historical'].includes(method)?[null]:grid).map(alpha=>({alpha,res:residuals(alpha)})).sort((a,b)=>mean(a.res.map(x=>x*x))-mean(b.res.map(x=>x*x)));
    const {alpha,res}=candidates[0],p=fit(train,j,method,alpha);penalties.push({size,task:tasks[j],method,alpha,validationResiduals:res});
    for(const r of test){const pred=p(r),prob=(1+res.filter(e=>Math.abs(clip(pred+e)-r.d[j])>=.02).length)/(res.length+2),y=r.y[j];f.push({size,task:tasks[j],step:r.step,end:r.end,method,origin:r.d[j],y,pred,prob,event:Math.abs(y-r.d[j])>=.02});}
   }
  }
  return {f,penalties};
 }
 const {f,penalties}=forecast(false),g=forecast(true).f;
 if(f.length!==270||f.some((r,i)=>r.pred!==g[i].pred||r.prob!==g[i].prob||r.y===g[i].y))throw Error('mutation failed');
 function score(a){return {n:a.length,mse:mean(a.map(r=>(r.pred-r.y)**2)),brier:mean(a.map(r=>(r.prob-Number(r.event))**2)),log:mean(a.map(r=>-Math.log(r.event?r.prob:1-r.prob)))};}
 const summarize=a=>Object.fromEntries(methods.map(m=>[m,score(a.filter(r=>r.method===m))])),overall=summarize(f),bySize=Object.fromEntries(sizes.map(s=>[s,summarize(f.filter(r=>r.size===s))])),sensitivity={};
 for(const m of methods.filter(m=>m!=='mixed')){sensitivity[m]={};for(const k of ['mse','brier','log']){const v=sizes.map(s=>{const z=summarize(f.filter(r=>r.size!==s));return z[m][k]-z.mixed[k]});sensitivity[m][k]=[Math.min(...v),Math.max(...v)];}}
 return {rows:rows.length,targets:f.length/5,events:f.filter(r=>r.method==='persistence'&&r.event).length,overall,bySize,sensitivity,mutation:{predictions:f.length,passed:true},penalties,forecasts:f};
}
function svg(r){
 const methods=Object.keys(r.overall),panels=[['mse','Point MSE × 1,000',1000],['brier','Event Brier score',1],['log','Event log loss',1]];
 let a=['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="350" viewBox="0 0 1050 350"><rect width="1050" height="350" fill="white"/><g font-family="Arial,sans-serif" fill="#222" font-size="13">','<text x="20" y="26" font-size="19" font-weight="bold">Pythia paired corpus contrast: held-out size and late checkpoints</text>'];
 for(const [i,[metric,label,scale]] of panels.entries()){const x=20+i*350,max=Math.max(...methods.map(m=>r.overall[m][metric]));a.push(`<text x="${x}" y="60" font-size="15" font-weight="bold">${label}</text>`);for(const [j,m] of methods.entries()){const v=r.overall[m][metric],y=80+j*43;a.push(`<text x="${x}" y="${y+16}">${m}</text><rect x="${x+90}" y="${y}" width="${v/max*185}" height="23" fill="${m==='mixed'?'#0072b2':'#929ba3'}"/><text x="${x+282}" y="${y+16}">${(v*scale).toFixed(3)}</text>`);}}
 a.push('<text x="20" y="330">54 paired contrast targets, three size clusters; lower is better. Event: absolute contrast change ≥ 0.02.</text></g></svg>');return a.join('\n')+'\n';
}
module.exports={run,svg};
if(require.main===module){const fs=require('node:fs'),path=require('node:path');const rows=['160m','410m','2.8b'].flatMap(s=>[s,s+'-deduped'].flatMap(t=>JSON.parse(fs.readFileSync(path.join(__dirname,'../2026-12-05-pythia-corpus-transfer',t+'.json'),'utf8'))));const r=run(rows);fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(r,null,2)+'\n');fs.writeFileSync(path.join(__dirname,'summary.svg'),svg(r));}
