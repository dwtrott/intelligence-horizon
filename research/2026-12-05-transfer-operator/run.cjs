// Node >=18; node run.cjs input.json outdir
function compute(input){
 const rows=input.rows.filter(r=>r.source!==r.target&&r.settings.length===7&&r.settings.every(v=>Number.isFinite(v.pm)&&v.pm>=0&&v.pm<=1));
 const tasks=[...new Set(rows.flatMap(r=>[r.source,r.target]))].sort(), settings=rows[0].settings.map(v=>v.setting).sort(), family=s=>s.includes("t5")?"T5":s.includes("gpt2")?"GPT2":"RoBERTa";
 const families=[...new Set(settings.map(family))].sort(), n=tasks.length, idx=Object.fromEntries(tasks.map((t,i)=>[t,i])), e=rows.map(r=>({i:idx[r.target],j:idx[r.source],target:r.target,source:r.source,y:Object.fromEntries(r.settings.map(s=>[s.setting,s.pm]))}));
 const mean=x=>x.reduce((a,b)=>a+b,0)/x.length, clip=x=>Math.min(1,Math.max(0,x)), dot=(x,y)=>x.reduce((a,v,i)=>a+v*y[i],0), zeros=()=>Array.from({length:n},()=>Array(n).fill(0)), matmul=(a,b)=>a.map(r=>Array.from({length:n},(_,j)=>r.reduce((s,v,k)=>s+v*b[k][j],0)));
 function fit(train){
  const y=e.map(r=>mean(train.map(s=>r.y[s]))), g=mean(y), a=Array(n).fill(0), b=Array(n).fill(0);
  for(let it=0;it<200;it++){
   for(let i=0;i<n;i++){const p=e.map((r,k)=>r.i===i?y[k]-g-b[r.j]:null).filter(v=>v!==null);a[i]=p.length?mean(p):0;}
   for(let j=0;j<n;j++){const p=e.map((r,k)=>r.j===j?y[k]-g-a[r.i]:null).filter(v=>v!==null);b[j]=p.length?mean(p):0;}
  }
  const additive=e.map(r=>g+a[r.i]+b[r.j]), R=zeros();e.forEach((r,k)=>{R[r.i][r.j]=y[k]-additive[k]});
  const RR=matmul(R,R);
  return {y,g,additive,R,hop:e.map(r=>RR[r.i][r.j])};
 }
 function svdParts(R){
  // Jacobi eigenvectors of R^T R, deterministic.
  const G=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>R.reduce((a,r)=>a+r[i]*r[j],0))),V=zeros();for(let i=0;i<n;i++)V[i][i]=1;
  for(let sweep=0;sweep<100;sweep++){
   let mx=0;for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){const off=G[i][j];mx=Math.max(mx,Math.abs(off));if(Math.abs(off)<1e-13)continue;const angle=.5*Math.atan2(2*off,G[j][j]-G[i][i]),c=Math.cos(angle),s=Math.sin(angle),a=G[i][i],b=G[j][j];
    for(let k=0;k<n;k++)if(k!==i&&k!==j){const x=G[k][i],y=G[k][j];G[k][i]=G[i][k]=c*x-s*y;G[k][j]=G[j][k]=s*x+c*y}
    G[i][i]=c*c*a-2*c*s*off+s*s*b;G[j][j]=s*s*a+2*c*s*off+c*c*b;G[i][j]=G[j][i]=0;
    for(let k=0;k<n;k++){const x=V[k][i],y=V[k][j];V[k][i]=c*x-s*y;V[k][j]=s*x+c*y}
   }if(mx<1e-12)break;
  }
  const order=Array.from({length:n},(_,i)=>i).sort((i,j)=>G[j][j]-G[i][i]), vectors=order.map(j=>V.map(r=>r[j]));
  const singular=order.map(j=>Math.sqrt(Math.max(0,G[j][j]))), parts=vectors.map(v=>{const u=R.map(r=>dot(r,v));return e.map(r=>u[r.i]*v[r.j])});
  let maxRecon=0;for(let k=0;k<e.length;k++)maxRecon=Math.max(maxRecon,Math.abs(parts.reduce((s,p)=>s+p[k],0)-R[e[k].i][e[k].j]));
  let orth=0;for(let i=0;i<n;i++)for(let j=0;j<n;j++)orth=Math.max(orth,Math.abs(dot(vectors[i],vectors[j])-(i===j?1:0)));
  if(maxRecon>1e-9||orth>1e-9)throw Error("SVD audit");
  return {singular,parts,maxRecon,orth};
 }
 const methods=["no_transfer","global_history","additive_main_effects","pair_history","rank1","rank2","rank3","two_hop"];
 function forecast(train,test){
  const f=fit(train), sv=svdParts(f.R);let numerator=0,denominator=0;
  for(const fam of [...new Set(train.map(family))]){
    const tr=train.filter(s=>family(s)!==fam),va=train.filter(s=>family(s)===fam);if(!tr.length)continue;const z=fit(tr);
    for(const s of va)for(let k=0;k<e.length;k++){numerator+=z.hop[k]*(e[k].y[s]-z.y[k]);denominator+=z.hop[k]**2;}
  }
  const beta=denominator>0?numerator/denominator:0, pred=[];
  for(const s of test)for(let k=0;k<e.length;k++){
    const r=e[k], values=[0,f.g,f.additive[k],f.y[k],...[1,2,3].map(rank=>f.additive[k]+sv.parts.slice(0,rank).reduce((a,p)=>a+p[k],0)),f.y[k]+beta*f.hop[k]];
    methods.forEach((m,i)=>pred.push({setting:s,family:family(s),target:r.target,source:r.source,method:m,pm:r.y[s],prediction:clip(values[i])}));
  }
  return {train,test,beta,singular:sv.singular,reconstructionError:sv.maxRecon,orthogonalityError:sv.orth,pred};
 }
 const primary=families.map(f=>forecast(settings.filter(s=>family(s)!==f),settings.filter(s=>family(s)===f)));
 const secondary=settings.map(s=>forecast(settings.filter(t=>t!==s),[s]));
 function score(p){const mse=mean(p.map(r=>(r.pm-r.prediction)**2)), log=mean(p.map(r=>{const v=Math.max(.01,Math.min(.99,r.prediction));return -r.pm*Math.log(v)-(1-r.pm)*Math.log(1-v)})), brier=mean(p.map(r=>(r.pm-r.prediction)**2+r.pm*(1-r.pm)));return {mse,log,brier,n:p.length};}
 function summarize(folds){
  const p=folds.flatMap(f=>f.pred),metrics=Object.fromEntries(methods.map(m=>[m,score(p.filter(r=>r.method===m))])),byFamily=Object.fromEntries(families.map(f=>[f,Object.fromEntries(methods.map(m=>[m,score(p.filter(r=>r.family===f&&r.method===m))]))])),bySetting=Object.fromEntries(settings.map(s=>[s,Object.fromEntries(methods.map(m=>[m,score(p.filter(r=>r.setting===s&&r.method===m))]))]));
  const sensitivity={};for(const m of methods){sensitivity[m]={};for(const base of ["additive_main_effects","pair_history"]){const v=families.map(f=>score(p.filter(r=>r.family!==f&&r.method===base)).mse-score(p.filter(r=>r.family!==f&&r.method===m)).mse);sensitivity[m][base]=[Math.min(...v),Math.max(...v)]}}
  return {metrics,byFamily,bySetting,sensitivity,folds};
 }
 // End-to-end mutation: refit entire outer procedure with destination PM flipped.
 let mutation=0;
 for(let i=0;i<primary.length;i++){const f=primary[i];for(const r of e)for(const s of f.test)r.y[s]=1-r.y[s];const g=forecast(f.train,f.test);for(let k=0;k<f.pred.length;k++)mutation=Math.max(mutation,Math.abs(f.pred[k].prediction-g.pred[k].prediction));for(const r of e)for(const s of f.test)r.y[s]=1-r.y[s];}
 if(mutation!==0)throw Error("leakage");
 return {tasks,settings,families,edges:e.length,missingDirectedEdges:tasks.flatMap(t=>tasks.filter(s=>s!==t&&!e.some(r=>r.target===t&&r.source===s)).map(s=>[s,t])),mutation,primary:summarize(primary),secondary:summarize(secondary)};
}
function plot(res){
 const ms=Object.entries(res.primary.metrics),W=900,H=460, max=Math.max(...ms.map(x=>x[1].mse)),esc=s=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;");
 let body=`<rect width="${W}" height="${H}" fill="white"/><text x="30" y="35" font-size="23" font-weight="bold">TaskWeb: held-out architecture families</text><text x="30" y="62" font-size="14">MSE of seed-aggregated positive-transfer fraction (lower is better)</text>`;
 ms.forEach(([m,v],i)=>{const y=91+i*40;body+=`<text x="30" y="${y+17}" font-size="15">${esc(m.replaceAll("_"," "))}</text><rect x="240" y="${y}" width="${540*v.mse/max}" height="24" fill="${m==="pair_history"?"#0072B2":m==="two_hop"?"#D55E00":"#8799aa"}"/><text x="${250+540*v.mse/max}" y="${y+17}" font-size="14">${v.mse.toFixed(5)}</text>`});body+=`<text x="30" y="437" font-size="12">441 directed task pairs × 7 settings; 3 related architecture groups. No temporal or Jacobian inference.</text>`;
 return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, sans-serif">${body}</svg>\n`;
}
module.exports={compute,plot};
if(require.main===module){const fs=require('fs'),path=require('path');const out=process.argv[3]||'.';fs.mkdirSync(out,{recursive:true});const r=compute(JSON.parse(fs.readFileSync(process.argv[2],'utf8')));fs.writeFileSync(path.join(out,'results.json'),JSON.stringify(r)+'\n');fs.writeFileSync(path.join(out,'results.svg'),plot(r));}
