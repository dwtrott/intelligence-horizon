'use strict';
function run(){
const poles=[.12,.22,.36,.50,.65,.78,.89,.96], truth=[[.2,.53,.9],[.32,.68,.95]], weights=[[.40,-.25,.55],[-.25,.60,.45]], names=['full','merged','merge_refit','prune_refit','grid_scratch','distill','additive','persistence','historical'];
function rng(seed){let s=seed>>>0;return()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296)}
function dot(a,b){return a.reduce((s,v,i)=>s+v*b[i],0)}
function feats(u,p){let y=p.map(()=>0);return u.map(v=>(y=y.map((w,i)=>p[i]*w+(1-p[i])*v)).slice())}
function fit(X,Y,lambda=.01){let n=X[0].length,A=Array.from({length:n},(_,i)=>Array.from({length:n+1},(_,j)=>j===i?lambda:0));
for(let k=0;k<X.length;k++)for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=X[k][i]*X[k][j];A[i][n]+=X[k][i]*Y[k]}
for(let i=0;i<n;i++){let q=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[q][i]))q=j;[A[i],A[q]]=[A[q],A[i]];let d=A[i][i];for(let j=i;j<=n;j++)A[i][j]/=d;for(let j=0;j<n;j++)if(j!==i){let f=A[j][i];for(let k=i;k<=n;k++)A[j][k]-=f*A[i][k]}}
return A.map(r=>r[n])}
function combine(g){let b=g.reduce((s,v)=>s+v[1],0),p=g.reduce((s,v)=>s+v[0]*v[1],0)/b,R=g.at(-1)[0];return {p,b,c:g.reduce((s,v)=>s+Math.abs(v[1])*(v[0]-p)**2,0)/(1-R)**2}}
function parts(g,k){if(!g.length)return k===0?[[]]:[];if(k===0||k>g.length)return [];let out=[];for(let i=1;i<=g.length;i++)for(let tail of parts(g.slice(i),k-1))out.push([combine(g.slice(0,i)),...tail]);return out}
function merge(w){let g=poles.map((p,i)=>[p,w[i]]).filter(v=>v[1]!==0),pos=g.filter(v=>v[1]>0),neg=g.filter(v=>v[1]<0),best=null;for(let k=0;k<=4;k++)for(let a of parts(pos,k))for(let b of parts(neg,4-k)){let v=[...a,...b],cost=v.reduce((s,z)=>s+z.c,0);if(!best||cost<best.cost)best={v,cost}}return {p:best.v.map(v=>v.p),w:best.v.map(v=>v.b),cost:best.cost}}
function gen(r,mode,count){return Array.from({length:count},()=>Array.from({length:2},()=>{let v=0;return Array.from({length:64},(_,t)=>{if(mode==='train')v=.65*v+.35*(2*r()-1);else if(mode==='iid')v=2*r()-1;else if(mode==='block'){if(t%8===0)v=2*r()-1}else if(mode==='pulse'){if(t%16===0)v=r()<.5?-1:1;else if(t%16===8)v=0}return v})}))}
function latent(u){return u.map((v,j)=>feats(v,truth[j]).map(x=>dot(x,weights[j])))}
function joint(z){return z[0].map((a,i)=>Math.tanh(4*a*z[1][i]))}
function predict(u,m){return u.map((v,j)=>feats(v,m[j].p).map(x=>dot(x,m[j].w)))}
function build(train,r){let noisy=train.map(u=>latent(u).map(z=>z.map(v=>v+.10*(2*r()-1))));let models={};models.full=[0,1].map(j=>({p:poles,w:fit(train.flatMap(u=>feats(u[j],poles)),noisy.flatMap(z=>z[j]))}));models.merged=models.full.map(m=>merge(m.w));
let refit=(ps,labels)=>ps.map((p,j)=>({p,w:fit(train.flatMap(u=>feats(u[j],p)),labels.flatMap(z=>z[j]))}));
models.merge_refit=refit(models.merged.map(m=>m.p),noisy);
models.prune_refit=refit(models.full.map(m=>poles.map((p,i)=>({p,w:Math.abs(m.w[i])})).sort((a,b)=>b.w-a.w).slice(0,4).map(v=>v.p).sort((a,b)=>a-b)),noisy);
models.grid_scratch=refit([[.12,.40,.68,.96],[.12,.40,.68,.96]],noisy);
models.distill=refit(models.merged.map(m=>m.p),train.map(u=>predict(u,models.full)));
let yy=noisy.flatMap(z=>joint(z)),X=train.flatMap(u=>{let z=predict(u,models.full);return z[0].map((a,i)=>[1,a,z[1][i]])});
return {models,add:fit(X,yy),mean:yy.reduce((s,v)=>s+v,0)/yy.length}}
function forecasts(u,b){let f={};for(let name of Object.keys(b.models))f[name]=joint(predict(u,b.models[name]));let z=predict(u,b.models.full);f.additive=z[0].map((a,i)=>dot([1,a,z[1][i]],b.add));f.historical=z[0].map(()=>b.mean);return f}
function contrast(v){return v[0]-v[1]-v[2]+v[3]}
let rows=[],maxWarmViolation=0,warmChecks=0;
for(let seed=1;seed<=24;seed++){let r=rng(1000+seed),train=gen(r,'train',12),b=build(train,r),testR=rng(100000+seed),loss={},contr={};
for(let mode of ['iid','block','pulse']){let accum=Object.fromEntries(names.map(n=>[n,0]));for(let u of gen(testR,mode,16)){let y=joint(latent(u)),f=forecasts(u,b);f.persistence=y.map((v,i)=>i?y[i-1]:b.mean);for(let n of names)accum[n]+=y.reduce((s,v,i)=>s+(f[n][i]-v)**2,0)/64}loss[mode]=Object.fromEntries(names.map(n=>[n,accum[n]/16]))}
let cs=[[-1,-1],[-1,1],[1,-1],[1,1]].map(s=>{let u=s.map(v=>Array.from({length:64},(_,i)=>i>=48?v:0)),y=joint(latent(u)),f=forecasts(u,b);f.persistence=y.map((v,i)=>i?y[i-1]:b.mean);return {y:y.at(-1),f:Object.fromEntries(names.map(n=>[n,f[n].at(-1)]))}});
let c=contrast(cs.map(x=>x.y));for(let n of names)contr[n]=Math.abs(contrast(cs.map(x=>x.f[n]))-c);
rows.push({seed,loss,contrast:contr,truthContrast:c,models:b.models});
}
// Warm-start analytical checks on same-sign two-pole clusters, signed inputs [-1,1] and initial states [-1,1].
let wr=rng(771);for(let trial=0;trial<256;trial++){let p=[.1+.4*wr(),.55+.4*wr()],w=[.05+wr(),.05+wr()],B=w[0]+w[1],r=dot(p,w)/B,R=p[1],initial=[2*wr()-1,2*wr()-1],z0=dot(w,initial)/B,z=z0,y=initial.slice(),cov=w.reduce((s,v,i)=>s+v*initial[i]*(p[i]-r),0),V=w.reduce((s,v,i)=>s+v*(p[i]-r)**2,0),A=2*V/(1-R)**2;
for(let t=0;t<=64;t++){let H=t===0?0:Math.abs(cov)*t*r**(t-1)+(t<2?0:.5*t*(t-1)*R**(t-2)*V);let err=Math.abs(dot(w,y)-B*z);maxWarmViolation=Math.max(maxWarmViolation,err-H-A);warmChecks++;let u=2*wr()-1;y=y.map((v,i)=>p[i]*v+(1-p[i])*u);z=r*z+(1-r)*u}}
let avg=(x)=>x.reduce((s,v)=>s+v,0)/x.length, all=Object.fromEntries(names.map(n=>[n,avg(rows.map(r=>avg(Object.values(r.loss).map(x=>x[n]))))])),perMode=Object.fromEntries(['iid','block','pulse'].map(m=>[m,Object.fromEntries(names.map(n=>[n,avg(rows.map(r=>r.loss[m][n]))]))])),contrastMean=Object.fromEntries(names.map(n=>[n,avg(rows.map(r=>r.contrast[n]))]));
let bootstrap=rng(982),intervals={};for(let n of names){let d=rows.map(r=>avg(Object.values(r.loss).map(x=>x[n]-x.full))),draws=Array.from({length:2000},()=>avg(d.map(()=>d[Math.floor(bootstrap()*d.length)]))).sort((a,b)=>a-b);intervals[n]={delta:avg(d),low:draws[50],high:draws[1949],wins:d.filter(x=>x<0).length}}
return {all,perMode,contrastMean,intervals,warmChecks,maxWarmViolation,rows}}
function plot(r){let names=Object.keys(r.all),max=Math.max(...Object.values(r.all)),maxC=Math.max(...Object.values(r.contrastMean));return '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="490" viewBox="0 0 1000 490"><rect width="1000" height="490" fill="white"/><g font-family="sans-serif" font-size="14" fill="#182a38"><text x="24" y="32" font-size="20">Synthetic held-out recurrent interaction prediction</text><text x="190" y="64">Mean joint MSE</text><text x="620" y="64">Absolute factorial contrast error</text>'+names.map((n,i)=>{let y=92+i*40;return '<text x="18" y="'+(y+15)+'">'+n+'</text><rect x="190" y="'+y+'" width="'+(r.all[n]/max*315)+'" height="23" fill="#31688e"/><text x="515" y="'+(y+15)+'">'+r.all[n].toFixed(6)+'</text><rect x="620" y="'+y+'" width="'+(r.contrastMean[n]/maxC*250)+'" height="23" fill="#b65c32"/><text x="880" y="'+(y+15)+'">'+r.contrastMean[n].toFixed(5)+'</text>'}).join('')+'<text x="24" y="475">24 seeds; 3 unseen input regimes; 4 vs 8 states per channel; no hardware timing claim.</text></g></svg>'}
if(typeof module!=='undefined')module.exports={run,plot};
if(typeof require!=='undefined'&&require.main===module){let r=run();console.log(process.argv.includes('--svg')?plot(r):JSON.stringify(r,null,2))}
