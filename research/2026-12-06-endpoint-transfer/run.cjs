// Frozen protocol: 2026-12-06-endpoint-transfer/protocol.md
const files=['c4-a','c4-b','rpj-a','rpj-b','rw-a','rw-b'];
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
const clamp=x=>Math.max(0,Math.min(1,x));
const models=['persistence','historical','own','proxy','compact','mixed'];
function solve(A,b){A=A.map((r,i)=>[...r,b[i]]);let n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let d=A[i][i];if(Math.abs(d)<1e-12)throw Error('singular');for(let j=i;j<=n;j++)A[i][j]/=d;for(let k=0;k<n;k++)if(k!==i){let f=A[k][i];for(let j=i;j<=n;j++)A[k][j]-=f*A[i][j]}}return A.map(r=>r[n]);}
function features(r,m){let {x,w,d,b,other,disp}=r;let a=[x,x*x,w,d,b,x*b,x*w];if(m==='proxy'||m==='mixed')a.push(other,other*other);if(m==='compact')a.push(other,x*other);if(m==='mixed')a.push(x*other,other*b,disp,x*disp);return a;}
function run(input){
const groups=new Map();for(const r of input){let key=r.c+'|'+r.a;if(!groups.has(key))groups.set(key,{});if(r.scores)groups.get(key)[r.m]=r;}
const good=[...groups.values()].filter(g=>[1,2,4,8].every(k=>g[k]));const tasks=Object.keys(good[0][1].scores).sort().filter(t=>good.every(g=>[1,2,4,8].every(k=>Number.isFinite(g[k].scores[t])&&g[k].scores[t]>=0&&g[k].scores[t]<=1)));
const rows=[];for(const g of good)for(const b0 of [1,2,4])for(const t of tasks){const {c,a,scores}=g[b0];const x=scores[t],otherValues=tasks.filter(v=>v!==t).map(v=>scores[v]),other=mean(otherValues),disp=Math.sqrt(mean(otherValues.map(v=>(v-other)**2)));const [w,d]=a.match(/\d+/g).map(Number);const y=g[b0*2].scores[t];rows.push({c,a,t,origin:b0,x,y,delta:y-x,w:Math.log(w),d:Math.log(d),b:Math.log2(b0),other,disp,event:Math.abs(y-x)>=.05?1:0});}
function fit(train,m){
if(m==='persistence')return r=>r.x;
const by=Object.fromEntries(tasks.map(t=>[t,train.filter(r=>r.t===t)]));
const ym=Object.fromEntries(tasks.map(t=>[t,mean(by[t].map(r=>r.delta))]));
if(m==='historical')return r=>clamp(r.x+ym[r.t]);
const raw=train.map(r=>features(r,m)),p=raw[0].length,mu=Array.from({length:p},(_,i)=>mean(raw.map(x=>x[i]))),sd=mu.map((u,i)=>Math.sqrt(mean(raw.map(x=>(x[i]-u)**2)))||1);
const standard=r=>features(r,m).map((x,i)=>(x-mu[i])/sd[i]);
const tm=Object.fromEntries(tasks.map(t=>{let v=by[t].map(standard);return [t,mu.map((_,i)=>mean(v.map(x=>x[i])))];}));
let A=Array.from({length:p},(_,i)=>Array.from({length:p},(_,j)=>+(i===j))),b=Array(p).fill(0);
for(const r of train){let z=standard(r).map((x,i)=>x-tm[r.t][i]),y=r.delta-ym[r.t];for(let i=0;i<p;i++){b[i]+=z[i]*y;for(let j=0;j<p;j++)A[i][j]+=z[i]*z[j]}}
let coef=solve(A,b);return r=>clamp(r.x+ym[r.t]+standard(r).reduce((s,v,i)=>s+coef[i]*(v-tm[r.t][i]),0));}
const forecasts=[];const corpora=[...new Set(rows.map(r=>r.c))].sort();for(const c of corpora)for(const origin of [2,4]){const tr=rows.filter(r=>r.c!==c&&r.origin<origin),te=rows.filter(r=>r.c===c&&r.origin===origin);if(!tr.length||!te.length)continue;for(const m of models){const f=fit(tr,m),res=tr.map(r=>r.y-f(r));for(const r of te){let pred=f(r),p=(1+res.filter(e=>Math.abs(clamp(pred+e)-r.x)>=.05).length)/(res.length+2);forecasts.push({c,a:r.a,t:r.t,origin,m,x:r.x,y:r.y,event:r.event,pred,p});}}const p=(1+tr.filter(r=>r.event).length)/(tr.length+2);for(const r of te)forecasts.push({c,a:r.a,t:r.t,origin,m:'prevalence',x:r.x,y:r.y,event:r.event,pred:null,p});}
function summarize(f){return Object.fromEntries([...models,'prevalence'].map(m=>{let rs=f.filter(r=>r.m===m);return [m,{n:rs.length,mse:m==='prevalence'?null:mean(rs.map(r=>(r.y-r.pred)**2)),brier:mean(rs.map(r=>(r.event-r.p)**2)),log:mean(rs.map(r=>-Math.log(r.event?r.p:1-r.p)))}]}))}
const by=(key)=>Object.fromEntries([...new Set(forecasts.map(r=>r[key]))].sort().map(v=>[v,summarize(forecasts.filter(r=>r[key]===v))]));
const sensitivity={};for(const key of ['c','a'])sensitivity[key]=Object.fromEntries([...new Set(forecasts.map(r=>r[key]))].map(v=>{let s=summarize(forecasts.filter(r=>r[key]!==v));return [v,{ownMinusMixed:s.own.mse-s.mixed.mse,ownMinusCompact:s.own.mse-s.compact.mse,fullMinusCompact:s.mixed.mse-s.compact.mse}]}));
const synthetic=[];for(let i=0;i<=100;i++){let k=i*.02,A=.7,D=-.7,BC=-k;let det=A*D-BC;let rho=Math.sqrt(Math.abs(det));let staticDerivative=A+BC/(1-D);synthetic.push({k,rho,staticDerivative,staticRadius:Math.abs(staticDerivative),det});}
return {inputCount:input.length,completeGroups:good.length,tasks,targets:forecasts.filter(r=>r.m==='persistence').length,events:forecasts.filter(r=>r.m==='persistence'&&r.event).length,summary:summarize(forecasts),byCorpus:by('c'),byArchitecture:by('a'),byOrigin:by('origin'),byTask:by('t'),sensitivity,synthetic,forecasts};}
module.exports={run,files};
if(require.main===module){const fs=require('fs'),path=require('path');const input=files.flatMap(s=>JSON.parse(fs.readFileSync(path.join(__dirname,'input-'+s+'.json'),'utf8')));fs.writeFileSync(process.argv[2]||path.join(__dirname,'results.json'),JSON.stringify(run(input))+'\n');}
