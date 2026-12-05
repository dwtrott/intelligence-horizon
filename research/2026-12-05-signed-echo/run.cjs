// Signed echo and paired-order audit. Node >=18; no dependencies.
function calculate(input) {
 const assert=(c,m)=>{if(!c)throw Error(m)};
 const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const clamp=x=>Math.max(-1,Math.min(1,x));
 const lam=1.2,h=.025,z=-.12857841507132228;
 function step(m,q,d,h0=h){
   const x=Math.tanh(lam*m+h0+d*q),y=Math.tanh(lam*m+h0-d*q);
   return [(x+y)/2,(x-y)/2];
 }
 const synth=[];
 for(const d of [-1.2,-.2,0,.2,1.2])for(const dose of [.001,.003,.01,.03,.1,.2]){
   const [m,Q]=step(z,dose,d),T=Math.tanh(lam*m+h);
   const plus=step(m,Q+dose,d)[0],minus=step(m,Q-dose,d)[0];
   const wp=Math.tanh(d*(Q+dose))**2,wm=Math.tanh(d*(Q-dose))**2;
   const exact=-T*(1-T*T)*(wp-wm)/((1-T*T*wp)*(1-T*T*wm));
   const echo=plus-minus,leading=-4*z*(1-z*z)**2*d**3*dose**2;
   assert(Math.abs(echo-exact)<1e-14,"echo formula");
   if(d)assert(Math.sign(-T*echo)===Math.sign(d),"sign");
   else assert(echo===0,"zero d");
   assert(Math.abs(step(m,Q+dose,d,-lam*m)[0]-step(m,Q-dose,d,-lam*m)[0])<1e-15,"zero second driver");
   assert(Math.abs(plus-step(m,-Q+dose,-d)[0])===Math.abs(plus-minus) || Math.abs(step(m,-Q+dose,-d)[0]-minus)<1e-15,"exchange");
   synth.push({d,dose,m,Q,T,plus,minus,echo,exact,leading,ratio:d?echo/leading:null,maxNoiseForSign:Math.abs(echo)/2,quotientWorstCaseError:Math.abs(echo)/2});
 }
 const runs=input.inputs.map(i=>{
   const rows=i.csv.trim().split(/\r?\n/).slice(1).map(line=>{
     const [seed,step,checkpoint,task,name,acc,k,n]=line.split(",");
     assert(Math.abs(Number(acc)-Number(k)/Number(n))<1e-12,"count mismatch");
     return {seed:+seed,step:+step,name,score:+acc,k:+k,n:+n,checkpoint};
   });
   return {architecture:i.name.replace(/_321$/,""),reverse:i.name.endsWith("_321"),rows};
 });
 const arch=[...new Set(runs.map(r=>r.architecture))].sort(),seeds=[...new Set(runs.flatMap(r=>r.rows.map(x=>x.seed)))].sort((a,b)=>a-b),tasks=[...new Set(runs.flatMap(r=>r.rows.map(x=>x.name)))].sort();
 assert(arch.length===3&&seeds.length===3&&tasks.length===3&&runs.length===6&&runs.reduce((s,r)=>s+r.rows.length,0)===216,"panel shape");
 function getRows(mutateSeed=null){
   const data=[];
   for(const a of arch)for(const seed of seeds){
     const f=runs.find(r=>r.architecture===a&&!r.reverse),r=runs.find(r=>r.architecture===a&&r.reverse);
     function get(run,t,task){const matched=run.rows.filter(x=>x.seed===seed&&x.step===t&&x.name===task);assert(matched.length===1,"unique record");const row=matched[0];return t===3&&seed===mutateSeed?1-row.score:row.score;}
     const contrast=(t,task)=>get(f,t,task)-get(r,t,task),mean=(t,task)=>(get(f,t,task)+get(r,t,task))/2;
     for(const task of tasks){
       assert(contrast(0,task)===0,"paired baseline");
       const own=contrast(2,task),others=tasks.filter(x=>x!==task),v=tasks.map(x=>contrast(2,x));
       const nullx=[contrast(1,task),own,mean(2,task),own*own];
       const addx=[...nullx,...others.flatMap(x=>[contrast(2,x),mean(2,x)])];
       const nonx=[...addx,v[0]*v[1],v[0]*v[2],v[1]*v[2]];
       data.push({a,seed,task,cell:a+"/"+task,origin:own,y:contrast(3,task),nullx,addx,nonx});
     }
   }return data;
 }
 const methods=["persistence","historical","common","additive","nonlinear"];
 const key={common:"nullx",additive:"addx",nonlinear:"nonx"};
 function solve(A,b){
   const n=b.length,M=A.map((r,i)=>[...r,b[i]]);
   for(let j=0;j<n;j++){
     let k=j;for(let i=j+1;i<n;i++)if(Math.abs(M[i][j])>Math.abs(M[k][j]))k=i;
     [M[j],M[k]]=[M[k],M[j]];assert(Math.abs(M[j][j])>1e-12,"singular ridge");
     const p=M[j][j];for(let l=j;l<=n;l++)M[j][l]/=p;
     for(let i=0;i<n;i++)if(i!==j){const v=M[i][j];for(let l=j;l<=n;l++)M[i][l]-=v*M[j][l];}
   }return M.map(r=>r[n]);
 }
 function fit(train,method){
   if(method==="persistence")return row=>row.origin;
   const groups=Object.fromEntries([...new Set(train.map(r=>r.cell))].map(c=>[c,train.filter(r=>r.cell===c)]));
   const muY=Object.fromEntries(Object.entries(groups).map(([c,g])=>[c,avg(g.map(r=>r.y))]));
   if(method==="historical")return row=>muY[row.cell];
   const f=key[method],p=train[0][f].length;
   const muX=Object.fromEntries(Object.entries(groups).map(([c,g])=>[c,Array.from({length:p},(_,j)=>avg(g.map(r=>r[f][j])))]));
   const center=r=>r[f].map((v,j)=>v-muX[r.cell][j]);
   const X=train.map(center),Y=train.map(r=>r.y-muY[r.cell]);
   const scale=Array.from({length:p},(_,j)=>Math.sqrt(avg(X.map(x=>x[j]**2)))||1);
   const std=x=>x.map((v,j)=>v/scale[j]);
   const Z=X.map(std),A=Array.from({length:p},(_,i)=>Array.from({length:p},(_,j)=>Z.reduce((s,x)=>s+x[i]*x[j],0)+(i===j?1:0)));
   const b=Array.from({length:p},(_,i)=>Z.reduce((s,x,k)=>s+x[i]*Y[k],0));
   const beta=solve(A,b);
   return row=>clamp(muY[row.cell]+std(center(row)).reduce((s,x,j)=>s+x*beta[j],0));
 }
 const event=(y,origin)=>Math.abs(y-origin)>=.05-1e-12;
 function outer(rows,seed){
   const tr=rows.filter(r=>r.seed!==seed),te=rows.filter(r=>r.seed===seed);
   return methods.flatMap(method=>{
     const pred=fit(tr,method);
     const residuals=seeds.filter(s=>s!==seed).flatMap(s=>{
       const inner=fit(tr.filter(r=>r.seed!==s),method);
       return tr.filter(r=>r.seed===s).map(r=>r.y-inner(r));
     });
     return te.map(r=>{
       const yhat=pred(r),p=(1+residuals.filter(e=>event(clamp(yhat+e),r.origin)).length)/(residuals.length+2);
       return {seed:r.seed,architecture:r.a,task:r.task,method,origin:r.origin,y:r.y,yhat,p,event:event(r.y,r.origin)};
     });
   });
 }
 const rows=getRows(),forecasts=seeds.flatMap(s=>outer(rows,s));
 let mutationChecks=0;
 for(const seed of seeds){const a=outer(rows,seed),b=outer(getRows(seed),seed);a.forEach((r,i)=>{assert(r.yhat===b[i].yhat&&r.p===b[i].p,"leakage");mutationChecks++;});}
 function metrics(f){return {mse:avg(f.map(r=>(r.y-r.yhat)**2)),brier:avg(f.map(r=>(Number(r.event)-r.p)**2)),logloss:avg(f.map(r=>-Math.log(r.event?r.p:1-r.p)))};}
 function byMethod(f){return Object.fromEntries(methods.map(m=>[m,metrics(f.filter(r=>r.method===m))]));}
 const overall=byMethod(forecasts),bySeed=Object.fromEntries(seeds.map(s=>[s,byMethod(forecasts.filter(r=>r.seed===s))]));
 const sensitivity=Object.fromEntries(methods.filter(m=>m!=="nonlinear").map(m=>[m,Object.fromEntries(["mse","brier","logloss"].map(k=>{
   const diffs=seeds.map(s=>{const v=byMethod(forecasts.filter(r=>r.seed!==s));return v[m][k]-v.nonlinear[k];});
   return [k,{min:Math.min(...diffs),max:Math.max(...diffs)}];
 }))]));
 const cancellation=arch.flatMap(a=>seeds.map(seed=>{
   const g=rows.filter(r=>r.a===a&&r.seed===seed),signed=avg(g.map(r=>r.y)),absolute=avg(g.map(r=>Math.abs(r.y)));
   return {a,seed,signed,absolute,hidden:absolute-Math.abs(signed),contrasts:Object.fromEntries(g.map(r=>[r.task,r.y]))};
 }));
 return {synthetic:synth,real:{nTargets:rows.length,nEvents:rows.filter(r=>event(r.y,r.origin)).length,forecasts,overall,bySeed,sensitivity,cancellation,meanAbsoluteAggregate:avg(cancellation.map(r=>Math.abs(r.signed))),meanTaskAbsolute:avg(cancellation.map(r=>r.absolute)),mutationChecks}};
}
function plot(r){
 const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;");
 let out='<svg xmlns="http://www.w3.org/2000/svg" width="960" height="560" viewBox="0 0 960 560"><rect width="960" height="560" fill="white"/><g font-family="Arial,sans-serif" fill="#222"><text x="42" y="34" font-size="21" font-weight="bold">Signed pulse echo and paired curriculum forecasts</text>';
 function txt(x,y,s,extra=''){out+='<text x="'+x+'" y="'+y+'" font-size="13" '+extra+'>'+esc(s)+'</text>';}
 function line(x1,y1,x2,y2,c="#ddd"){out+='<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'"/>';}
 txt(56,68,"A. Synthetic echo magnitude (log-log)");
 const sx=d=>65+(Math.log10(d)+3)/Math.log10(200)*370,sy=v=>325-(Math.log10(v)+10)/9*235;
 for(let p=-10;p<=-1;p++){line(65,sy(10**p),435,sy(10**p));txt(59,sy(10**p)+4,"1e"+p,'text-anchor="end"');}
 for(const d of [.001,.01,.1,.2])txt(sx(d),347,d,'text-anchor="middle"');
 txt(250,372,"Pulse amplitude",'text-anchor="middle"');
 for(const [d,c] of [[.2,"#0072B2"],[1.2,"#D55E00"]]){
   const rows=r.synthetic.filter(x=>x.d===d);
   out+='<polyline fill="none" stroke="'+c+'" stroke-width="2.5" points="'+rows.map(x=>sx(x.dose)+','+sy(Math.abs(x.echo))).join(" ")+'"/>';
   for(const x of rows)out+='<circle cx="'+sx(x.dose)+'" cy="'+sy(Math.abs(x.echo))+'" r="3.5" fill="'+c+'"/>';
 }
 txt(72,400,"Blue: d=.2; orange: d=1.2. Sign reverses for negative d.");
 txt(500,68,"B. Real paired-order point MSE (×1000)");
 const entries=Object.entries(r.real.overall),max=Math.max(...entries.map(([m,v])=>v.mse))*1.1;
 entries.forEach(([m,v],i)=>{const y=98+i*53;txt(500,y,m);out+='<rect x="500" y="'+(y+8)+'" width="'+(350*v.mse/max)+'" height="18" fill="'+(m==="nonlinear"?"#D55E00":"#0072B2")+'"/>';txt(507+350*v.mse/max,y+22,(1000*v.mse).toFixed(2));});
 txt(500,400,"Three held-out seed groups; reused data.");
 txt(42,453,"C. Mean absolute final order contrast across nine architecture-seed pairs");
 const vals=[["Absolute aggregate",r.real.meanAbsoluteAggregate],["Mean task absolute",r.real.meanTaskAbsolute]];
 vals.forEach(([n,v],i)=>{txt(42,480+i*30,n);out+='<rect x="230" y="'+(465+i*30)+'" width="'+(500*v/Math.max(...vals.map(x=>x[1])))+'" height="19" fill="#0072B2"/>';txt(240+500*v/Math.max(...vals.map(x=>x[1])),480+i*30,(100*v).toFixed(2)+" pp");});
 txt(42,548,"Synthetic response and real curriculum contrasts are distinct estimands; neither establishes causal LLM coupling.");
 return out+'</g></svg>\n';
}
if(typeof module!=="undefined")module.exports={calculate,plot};
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),r=calculate(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),dir=process.argv[3]||".";
 fs.mkdirSync(dir,{recursive:true});fs.writeFileSync(path.join(dir,"results.json"),JSON.stringify(r,null,2)+"\n");fs.writeFileSync(path.join(dir,"results.svg"),plot(r));
}
