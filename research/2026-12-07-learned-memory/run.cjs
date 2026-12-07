function runSynthetic(){
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,grid=[.5,.6,.7,.8,.9,.93,.95,.97,.99],T=192;
 function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)/4294967296}}
 function sequence(a,b,seed,regime,noise){let r=rng(seed),q=rng(seed^0x7812a35c),u=[],y=[],obs=[],z=0,w=0,v=0;for(let t=0;t<T;t++){if(regime==="iid")v=2*r()-1;else if(regime==="block"){if(t%24===0)v=2*r()-1}else v=(t%2?1:-1)*r();u.push(v);z=a*z+(1-a)*v;w=b*w+(1-b)*v;y.push(.6*z+.4*w);obs.push(y[t]+(noise?.02*(q()-.5):0))}return {u,y,obs}}
 function features(u,spec){let z=spec.poles?.map(()=>0);return u.map((v,t)=>{if(z){z=z.map((w,i)=>spec.poles[i]*w+(1-spec.poles[i])*v);return [1,...z]}return [1,...Array.from({length:spec.L},(_,j)=>u[t-j]??0)]})}
 function solve(A,b){let M=A.map((r,i)=>[...r,b[i]]),n=b.length;for(let j=0;j<n;j++){let p=j;for(let i=j+1;i<n;i++)if(Math.abs(M[i][j])>Math.abs(M[p][j]))p=i;[M[j],M[p]]=[M[p],M[j]];let d=M[j][j];if(Math.abs(d)<1e-14)throw Error("singular");for(let k=j;k<=n;k++)M[j][k]/=d;for(let i=0;i<n;i++)if(i!==j){let v=M[i][j];for(let k=j;k<=n;k++)M[i][k]-=v*M[j][k]}}return M.map(r=>r[n])}
 function fit(seqs,spec){let n=1+(spec.poles?.length??spec.L),A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j&&i>0?1e-6:0)),b=Array(n).fill(0);for(const s of seqs){let X=features(s.u,spec);for(let t=0;t<T;t++){let x=X[t];for(let i=0;i<n;i++){b[i]+=x[i]*s.obs[t];for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j]}}}return {spec,w:solve(A,b)}}
 function predict(s,m){return features(s.u,m.spec).map(x=>x.reduce((v,z,i)=>v+z*m.w[i],0))}
 function valMSE(ss,m){return mean(ss.map(s=>mean(predict(s,m).map((v,t)=>(v-s.obs[t])**2))))}
 function select(train,val,specs){let candidates=specs.map(spec=>{let m=fit(train,spec);return {m,loss:valMSE(val,m)}}).sort((a,b)=>a.loss-b.loss);return {model:candidates[0].m,validationMSE:candidates[0].loss,candidates:candidates.map(c=>({spec:c.m.spec,mse:c.loss}))}}
 function lower(a,x){let l=0,r=a.length;while(l<r){let m=(l+r)>>1;if(a[m]<x)l=m+1;else r=m}return l}
 function upper(a,x){let l=0,r=a.length;while(l<r){let m=(l+r)>>1;if(a[m]<=x)l=m+1;else r=m}return l}
 function evalSeq(s,m,res){let pred=predict(s,m),prob=pred.map(v=>(1+upper(res,-.25-v)+res.length-lower(res,.25-v))/(res.length+2)),events=s.y.map(v=>+(Math.abs(v)>=.25));return {mse:mean(pred.map((v,t)=>(v-s.y[t])**2)),brier:mean(prob.map((v,t)=>(v-events[t])**2)),log:mean(prob.map((v,t)=>-Math.log(events[t]?v:1-v))),events:events.reduce((a,b)=>a+b,0),pred,prob,truth:s.y}}
 function boot(d,seed){let r=rng(seed),v=Array.from({length:4000},()=>mean(d.map(()=>d[Math.floor(r()*d.length)]))).sort((a,b)=>a-b);return {mean:mean(d),range:[v[100],v[3899]]}}
 const cases=[];
 for(const [ci,[a,b]] of [[.7,.97],[.95,.97]].entries()){
  let seedbase=0x213b4c29+ci*1000000,train=Array.from({length:24},(_,i)=>sequence(a,b,seedbase+7919*i,"iid",true)),val=Array.from({length:12},(_,i)=>sequence(a,b,seedbase+300000+7919*i,"iid",true));
  let specs={instant:[{L:1}],single:grid.map(a=>({poles:[a]})),two:grid.flatMap((a,i)=>grid.slice(i+1).map(b=>({poles:[a,b]}))),fir2:[{L:2}],fir8:[{L:8}],fir32:[{L:32}],fir64:[{L:64}]},fits=Object.fromEntries(Object.entries(specs).map(([k,s])=>[k,select(train,val,s)])),residuals=Object.fromEntries(Object.entries(fits).map(([k,f])=>[k,val.flatMap(s=>predict(s,f.model).map((p,t)=>s.obs[t]-p)).sort((a,b)=>a-b)]));
  let regimes={};for(const [ri,regime] of ["iid","block","alternating"].entries()){
   let test=Array.from({length:24},(_,i)=>sequence(a,b,seedbase+500000+ri*2000000+7919*i,regime,false)),runs=Object.fromEntries(Object.entries(fits).map(([k,f])=>[k,test.map(s=>evalSeq(s,f.model,residuals[k]))])),scores=Object.fromEntries(Object.entries(runs).map(([k,rr])=>[k,{rmse:Math.sqrt(mean(rr.map(r=>r.mse))),brier:mean(rr.map(r=>r.brier)),log:mean(rr.map(r=>r.log))}])),contrasts={};
   for(const k of ["single","fir2","fir64"])for(const metric of ["mse","brier","log"])contrasts[k+"_"+metric]=boot(runs[k].map((r,i)=>r[metric]-runs.two[i][metric]),seedbase+ri+metric.length*100+k.length);
   let mutation=Object.entries(fits).every(([k,f])=>test.every((s,i)=>{let r=evalSeq({...s,y:s.y.map(v=>-v+.123),obs:s.obs.map(v=>v+1)},f.model,residuals[k]);return JSON.stringify([r.pred,r.prob])===JSON.stringify([runs[k][i].pred,runs[k][i].prob])}));if(!mutation)throw Error("mutation");
   // Keep per-trajectory scores, not redundant arrays; deterministic generator reproduces inputs/targets.
   regimes[regime]={scores,contrasts,events:runs.two.reduce((s,r)=>s+r.events,0),mutation,runs:Object.fromEntries(Object.entries(runs).map(([k,rr])=>[k,rr.map(({mse,brier,log,events})=>({mse,brier,log,events}))]))};
  }
  cases.push({a,b,fits,regimes});
 }
 return {T,cases,grid,trainN:24,valN:12,testN:24,threshold:.25,noiseHalfWidth:.01};
}
function plot(syn,real){
 const esc=s=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;");
 let s='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800" viewBox="0 0 1200 800"><rect width="1200" height="800" fill="white"/><g font-family="Arial,sans-serif" fill="#222"><text x="26" y="34" font-size="23" font-weight="bold">Learned recurrent state: generalization under changed excitation</text><text x="26" y="57" font-size="14">Constructed trajectories (left); reused held-size Pythia forecasts (right). Lower is better.</text>';
 for(let c=0;c<2;c++){let o=syn.cases[c],keys=["instant","single","two","fir2","fir8","fir32","fir64"],max=Math.max(...Object.values(o.regimes).flatMap(r=>keys.map(k=>r.scores[k].rmse))),y0=95+c*335;s+=`<text x="26" y="${y0}" font-size="16" font-weight="bold">True poles ${o.a}, ${o.b}: held-out RMSE</text>`;["iid","block","alternating"].forEach((r,j)=>{let x=120+j*155;s+=`<text x="${x}" y="${y0+22}" font-size="13">${r}</text>`;keys.forEach((k,i)=>{let y=y0+34+i*31,v=o.regimes[r].scores[k].rmse,w=110*v/max;if(j===0)s+=`<text x="26" y="${y+12}" font-size="12">${k}</text>`;s+=`<rect x="${x}" y="${y}" width="${w}" height="15" fill="${k==="two"?"#0072b2":k==="single"?"#009e73":"#999"}"/><text x="${x}" y="${y+28}" font-size="10">${v.toFixed(4)}</text>`})});s+=`<text x="26" y="${y0+272}" font-size="12">Selected poles: single ${o.fits.single.model.spec.poles}; two ${o.fits.two.model.spec.poles}</text>`}
 for(const [j,key,label,fac] of [[0,"mse","Point MSE × 1000",1000],[1,"log","Event log loss",1]]){let vals=Object.entries(real.pooled).filter(([k,v])=>v[key]!==null),max=Math.max(...vals.map(([k,v])=>v[key])),y0=95+j*335;s+=`<text x="620" y="${y0}" font-size="16" font-weight="bold">${label}</text>`;vals.forEach(([k,v],i)=>{let y=y0+16+i*25,w=310*v[key]/max;s+=`<text x="620" y="${y+12}" font-size="12">${esc(k)}</text><rect x="765" y="${y}" width="${w}" height="16" fill="${k.startsWith("crossRec")?"#d55e00":k==="common"?"#0072b2":"#999"}"/><text x="${774+w}" y="${y+12}" font-size="11">${(fac*v[key]).toFixed(4)}</text>`})}
 return s+'<text x="26" y="778" font-size="12">Synthetic learned kernels do not establish LLM architecture savings. Pythia sensitivity is not independent replication.</text></g></svg>';
}
module.exports={runSynthetic,plot};
if(require.main===module){const fs=require("node:fs");const real=require("./real.cjs").run(JSON.parse(fs.readFileSync(process.argv[2],"utf8")));const synthetic=runSynthetic();fs.writeFileSync("results.json",JSON.stringify({synthetic,real},null,2)+"\n");fs.writeFileSync("summary.svg",plot(synthetic,real));}
