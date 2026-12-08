// CPU-only. Node: node run.cjs blimp.csv output.json
function run(csv, audit=true) {
 const steps=[128,256,512,1000,2000,4000,8000,16000,32000,64000,128000], origins=[8000,16000,32000,64000];
 const names=['persistence','historical','taskDrift','common','proxy','mixed'];
 const raw=csv.trim().split(/\r?\n/).slice(1).map(l=>l.split(','));
 const sizes=[...new Set(raw.map(r=>Number(r[0].match(/-(\d+)m$/)[1])))].sort((a,b)=>a-b);
 const tasks=[...new Set(raw.map(r=>r[2]))].sort(), pairs=[...new Set(raw.map(r=>r[3]+':'+r[4]))].sort();
 if(raw.length!==67000||sizes.length!==5||tasks.length!==67||pairs.length!==10)throw Error('unexpected source shape');
 const T=tasks.length, index=new Map(tasks.map((t,i)=>[t,i])), panel=new Map(), key=(s,p,t)=>s+'/'+p+'/'+t;
 let negatives=0,minKL=0;
 for(const r of raw){let v=Number(r[5]),t=Number(r[1].slice(4));if(!Number.isFinite(v))throw Error('nonfinite');if(v<0){negatives++;minKL=Math.min(minKL,v)}if(!steps.includes(t))continue;
 const k=key(Number(r[0].match(/-(\d+)m$/)[1]),r[3]+':'+r[4],t);if(!panel.has(k))panel.set(k,Array(T).fill(null));const a=panel.get(k),j=index.get(r[2]);if(a[j]!==null)throw Error('duplicate');v=Math.max(0,v);a[j]=v/(1+v)}
 if(panel.size!==sizes.length*pairs.length*steps.length||[...panel.values()].some(a=>a.some(x=>x===null)))throw Error('incomplete panel');
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const clip=x=>Math.min(1,Math.max(0,x));
 function rows(s,p,i){const a=panel.get(key(s,p,steps[i])),b=panel.get(key(s,p,steps[i-1])),c=panel.get(key(s,p,steps[i+1]));
 const h=Array.from({length:i+1},(_,j)=>panel.get(key(s,p,steps[j])));const sumA=a.reduce((x,y)=>x+y,0),sumB=b.reduce((x,y)=>x+y,0);
 return a.map((x,j)=>{const d=x-b[j],hist=mean(h.map(v=>v[j])),ag=(sumA-x)/(T-1),ad=(sumA-sumB-d)/(T-1),l=Math.log2(s),t=Math.log2(steps[i]);
 return {j,x,y:c[j],hist,f:[x,d,hist,l,t,x*x,d*d,x*d,x*t,d*t,x*l,d*l,t*t,l*l,ag,ad,ag*ag,ad*ad,ag*x,ad*x,ag*d,ad*d]}})}
 const rowsCache=new Map();const get=(s,p,i)=>{const k=key(s,p,i);if(!rowsCache.has(k))rowsCache.set(k,rows(s,p,i));return rowsCache.get(k)};
 function solve(A,b){const n=b.length;A=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let p=i;for(let k=i+1;k<n;k++)if(Math.abs(A[k][i])>Math.abs(A[p][i]))p=k;[A[i],A[p]]=[A[p],A[i]];const a=A[i][i];if(Math.abs(a)<1e-12)throw Error('singular');for(let j=i;j<=n;j++)A[i][j]/=a;for(let k=0;k<n;k++)if(k!==i){const a=A[k][i];for(let j=i;j<=n;j++)A[k][j]-=a*A[i][j]}}return A.map(r=>r[n])}
 function models(train){const q=22,n=train.length,mu=Array(q).fill(0),sd=Array(q).fill(0),dr=Array(T).fill(0),ct=Array(T).fill(0);let ym=0;
 for(const r of train){const y=r.y-r.x;ym+=y;dr[r.j]+=y;ct[r.j]++;for(let j=0;j<q;j++)mu[j]+=r.f[j]}
 ym/=n;for(let j=0;j<q;j++)mu[j]/=n;for(const r of train)for(let j=0;j<q;j++)sd[j]+=(r.f[j]-mu[j])**2;
 for(let j=0;j<q;j++)sd[j]=Math.sqrt(sd[j]/n)||1;
 for(let j=0;j<T;j++)dr[j]/=ct[j];
 const A=Array.from({length:q},()=>Array(q).fill(0)),b=Array(q).fill(0);
 for(const r of train){const z=r.f.map((x,j)=>(x-mu[j])/sd[j]),y=r.y-r.x-ym;for(let j=0;j<q;j++){b[j]+=z[j]*y;for(let k=0;k<=j;k++)A[j][k]+=z[j]*z[k]}}
 for(let j=0;j<q;j++){A[j][j]+=1;for(let k=0;k<j;k++)A[k][j]=A[j][k]}
 const betas=[14,16,22].map(k=>solve(A.slice(0,k).map(r=>r.slice(0,k)),b.slice(0,k)));
 return r=>[r.x,r.hist,clip(r.x+dr[r.j]),...betas.map(beta=>clip(r.x+ym+beta.reduce((s,v,j)=>s+v*(r.f[j]-mu[j])/sd[j],0)))];
 }
 const threshold=.02;
 function fold(s,p,origin){const i=steps.indexOf(origin),seeds=p.split(':'),tr=[],cal=[];for(const z of sizes)if(z!==s)for(const k of pairs)if(k.split(':').every(v=>!seeds.includes(v))){for(let j=1;j<i-1;j++)tr.push(...get(z,k,j));cal.push(...get(z,k,i-1))}
 const pred=models(tr),res=names.map(()=>[]);
 for(const r of cal){const a=pred(r);for(let k=0;k<names.length;k++)res[k].push(r.y-a[k])}
 res.forEach(a=>a.sort((a,b)=>a-b));
 function lower(a,x){let l=0,h=a.length;while(l<h){const m=(l+h)>>1;if(a[m]<x)l=m+1;else h=m}return l}
 function upper(a,x){let l=0,h=a.length;while(l<h){const m=(l+h)>>1;if(a[m]<=x)l=m+1;else h=m}return l}
 return get(s,p,i).map(r=>{const a=pred(r),pr=a.map((v,k)=>{const b=res[k];let hits=0;if(r.x-threshold>=0)hits+=upper(b,r.x-threshold-v);if(r.x+threshold<=1)hits+=b.length-lower(b,r.x+threshold-v);return (hits+.5)/(b.length+1)});
 return {s,p,origin,j:r.j,x:r.x,y:r.y,event:Math.abs(r.y-r.x)>=threshold?1:0,pred:a,prob:pr}});
 }
 const forecasts=[];for(const s of sizes)for(const p of pairs)for(const origin of origins)forecasts.push(...fold(s,p,origin));
 function score(a){return names.map((n,k)=>({name:n,mse:mean(a.map(r=>(r.y-r.pred[k])**2)),brier:mean(a.map(r=>(r.event-r.prob[k])**2)),log:mean(a.map(r=>-Math.log(r.event?r.prob[k]:1-r.prob[k])))}))}
 const pooled=score(forecasts),bySize=sizes.map(s=>({s,scores:score(forecasts.filter(r=>r.s===s))})),byOrigin=origins.map(origin=>({origin,scores:score(forecasts.filter(r=>r.origin===origin))}));
 const advantage=(a)=>{const z=score(a);return {mse:z[3].mse-z[5].mse,brier:z[3].brier-z[5].brier,log:z[3].log-z[5].log}};
 const leaveSize=sizes.map(s=>({s,...advantage(forecasts.filter(r=>r.s!==s))})),leaveSeed=[1,3,5,7,9].map(s=>({s,...advantage(forecasts.filter(r=>!r.p.split(':').includes(String(s))))}));
 let rand=931;const rng=()=>((rand=(Math.imul(rand,1664525)+1013904223)>>>0)/4294967296);const bs=[];for(let i=0;i<4000;i++){let v=0;for(let j=0;j<sizes.length;j++){const z=bySize[Math.floor(rng()*sizes.length)].scores;v+=z[3].mse-z[5].mse}bs.push(v/sizes.length)}bs.sort((a,b)=>a-b);
 let mutation=null;if(audit){const s=sizes[0],p=pairs[0],o=origins[0],i=steps.indexOf(o);const before=fold(s,p,o),k=key(s,p,steps[i+1]),orig=panel.get(k);panel.set(k,orig.map(v=>1-v));rowsCache.clear();const after=fold(s,p,o);mutation={changed:orig.filter((x,i)=>x!==1-x).length,predictionsUnchanged:JSON.stringify(before.map(r=>[r.pred,r.prob]))===JSON.stringify(after.map(r=>[r.pred,r.prob]))};if(!mutation.predictionsUnchanged)throw Error('mutation failed');panel.set(k,orig)}
 return {sourceRows:raw.length,negatives,minKL,sizes,tasks,pairs,origins,threshold,n:forecasts.length,events:forecasts.reduce((s,r)=>s+r.event,0),pooled,bySize,byOrigin,leaveSize,leaveSeed,bootstrap:[bs[100],bs[3899]],mutation,forecasts};
}
if(typeof module!=='undefined')module.exports={run};
if(typeof require!=='undefined'&&typeof module!=='undefined'&&require.main===module){const fs=require('fs');fs.writeFileSync(process.argv[3],JSON.stringify(run(fs.readFileSync(process.argv[2],'utf8'))));}
