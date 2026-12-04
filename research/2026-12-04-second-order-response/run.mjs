import fs from "node:fs";
export function run(input,mutate=false){
 const tasks=["fomc","scienceqa","numgluecm"], modes=["persistence","historical","null","additive","interaction"], avg=a=>a.reduce((s,x)=>s+x,0)/a.length, clip=x=>Math.max(-1,Math.min(1,x)), rows=[];
 for(const f of input.inputs){
  const arch=f.name.replace(/_321$/,""),order=+f.name.endsWith("_321"),table=new Map();
  for(const line of f.csv.trim().split(/\r?\n/).slice(1)){
   const [seed,step,ct,et,task,acc,correct,total]=line.split(","), key=seed+"|"+step, rec=table.get(key)||{x:Array(3).fill(null),dest:+ct.slice(-1)-1},j=tasks.indexOf(task);
   if(j<0||rec.x[j]!==null||Math.abs(+acc-correct/total)>1e-12)throw Error("bad panel");
   rec.x[j]=+correct/+total;table.set(key,rec);
  }
  const seeds=[...new Set([...table.keys()].map(k=>+k.split("|")[0]))].sort((a,b)=>a-b);
  if(seeds.length!==3||table.size!==12)throw Error("bad coverage");
  for(let a=0;a<3;a++)for(let b=a+1;b<3;b++)for(let step=2;step<=3;step++){
   const x=table.get(seeds[a]+"|"+(step-1)).x,z=table.get(seeds[b]+"|"+(step-1)).x,ya=table.get(seeds[a]+"|"+step),yb=table.get(seeds[b]+"|"+step);
   if(ya.dest!==yb.dest||ya.dest!==(order?3-step:step-1)||[...x,...z,...ya.x,...yb.x].some(v=>v===null))throw Error("missing/order");
   const d=x.map((v,i)=>v-z[i]), mean=x.map((v,i)=>(v+z[i])/2),pair=seeds[a]+":"+seeds[b];
   for(let j=0;j<3;j++){const y=ya.x[j]-yb.x[j];rows.push({arch,order,pair,step,dest:ya.dest,j,d,mean,x,z,y:mutate&&step===3?-y:y});}
  }
 }
 const archs=[...new Set(rows.map(r=>r.arch))].sort();
 function features(r,mode){
  const v=r.d[r.j],m=r.mean[r.j],t=tasks.map((_,i)=>+(r.dest===i)), f=[r.order,...t,v,m,v*m,...t.map(z=>z*v),r.order*v];
  if(mode==="additive"||mode==="interaction")f.push(...r.d.filter((_,i)=>i!==r.j));
  if(mode==="interaction")for(let i=0;i<3;i++)for(let j=i+1;j<3;j++)f.push(r.x[i]*r.x[j]-r.z[i]*r.z[j]);
  return f;
 }
 function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[p][i]))p=j;[M[p],M[i]]=[M[i],M[p]];const d=M[i][i];if(Math.abs(d)<1e-12)throw Error("singular");for(let k=i;k<=n;k++)M[i][k]/=d;for(let j=0;j<n;j++)if(j!==i){const t=M[j][i];for(let k=i;k<=n;k++)M[j][k]-=t*M[i][k]}}return M.map(r=>r[n])}
 function model(train,j,mode){
  const a=train.filter(r=>r.j===j),y=a.map(r=>r.y-r.d[j]);if(mode==="persistence")return r=>r.d[j];
  if(mode==="historical")return r=>{const m=a.filter(q=>q.pair===r.pair&&q.dest===r.dest),n=a.filter(q=>q.pair===r.pair),s=m.length?m:n.length?n:a;return clip(r.d[j]+avg(s.map(q=>q.y-q.d[j])))};
  const f=a.map(r=>features(r,mode)),p=f[0].length,mu=Array.from({length:p},(_,i)=>avg(f.map(x=>x[i]))),sd=mu.map((m,i)=>Math.sqrt(avg(f.map(x=>(x[i]-m)**2)))||1),std=x=>x.map((v,i)=>(v-mu[i])/sd[i]),X=f.map(std),ym=avg(y),G=mu.map((_,i)=>mu.map((_,k)=>avg(X.map(x=>x[i]*x[k]))+(i===k?.1:0))),b=mu.map((_,i)=>avg(X.map((x,k)=>x[i]*(y[k]-ym)))),w=solve(G,b);
  return r=>clip(r.d[j]+ym+std(features(r,mode)).reduce((s,v,i)=>s+v*w[i],0));
 }
 const pred=[];
 for(const g of archs){const train=rows.filter(r=>r.arch!==g&&r.step===2),test=rows.filter(r=>r.arch===g&&r.step===3);
  for(const mode of modes)for(let j=0;j<3;j++){
   const m=model(train,j,mode),errors=[];
   for(const h of archs.filter(x=>x!==g)){const inner=model(train.filter(r=>r.arch!==h),j,mode);for(const r of train.filter(r=>r.arch===h&&r.j===j))errors.push(r.y-inner(r))}
   for(const r of test.filter(r=>r.j===j)){const p=m(r),event=+(Math.abs(r.y-r.d[j])+1e-12>=.05),prob=(1+errors.filter(e=>Math.abs(clip(p+e)-r.d[j])+1e-12>=.05).length)/(2+errors.length);pred.push({...r,mode,p,event,prob})}
  }
 }
 const score=a=>({n:a.length,mse:avg(a.map(r=>(r.y-r.p)**2)),logloss:avg(a.map(r=>-Math.log(r.event?r.prob:1-r.prob))),brier:avg(a.map(r=>(r.prob-r.event)**2))});
 const scores=Object.fromEntries(modes.map(m=>[m,score(pred.filter(r=>r.mode===m))])),folds=archs.map(g=>({arch:g,scores:Object.fromEntries(modes.map(m=>[m,score(pred.filter(r=>r.arch===g&&r.mode===m))]))}));
 const sensitivity=Object.fromEntries(["null","additive","persistence","historical"].map(m=>{const d=folds.map(f=>f.scores[m].mse-f.scores.interaction.mse),s=d.map((_,i)=>avg(d.filter((_,j)=>j!==i)));return [m,{groups:d,range:[Math.min(...s),Math.max(...s)]}]}));
 // Stationary contrast f_+ - f_- at the origin. Directional curvature along e2 = 4 beta.
 // f_+ = tanh(a x + beta y^2), f_- = tanh(a x - beta y^2).
 // Along e2, difference = 2 tanh(beta h^2); |tanh z-z|<=|z|^3/3.
 // Second central difference error <= (4/3) beta^3 h^4 + 8 eta / h^2 (two maps).
 const a=.7,beta=.4,hs=[.001,.003,.01,.03,.1,.2],etas=[0,1e-8,1e-6,1e-4,.001],sweep=[];
 for(const eta of etas)for(const h of hs){
  const estimate=4*Math.tanh(beta*h*h)/(h*h),truth=4*beta, trunc=4/3*beta**3*h**4, radius=trunc+8*eta/(h*h);
  if(Math.abs(estimate-truth)>trunc+1e-12)throw Error("truncation violation");
  sweep.push({eta,h,estimate,truth,trunc,radius,lower:Math.max(0,estimate-radius)});
 }
 // bounded coupled map at a=1: x'=tanh(k x + b x y), y'=tanh(h0 y + g x^2).
 // Cubic normal form b*g/(1-h0)-1/3 at k=1; positive and negative examples.
 const branches=[0,.2,.4,.6].map(b=>({b,g:.5,h0:.5,cubic:b*.5/(1-.5)-1/3}));
 return {counts:{rows:rows.length,heldOut:pred.length/modes.length,events:pred.filter(r=>r.mode==="null"&&r.event).length},scores,folds,sensitivity,pred,sweep,branches};
}
export function plot(r){
 const names=Object.keys(r.scores),colors=["#68798b","#8497a8","#0072b2","#009e73","#d55e00"],max=Math.max(...names.map(n=>r.scores[n].mse))*1.2;
 let s='<svg xmlns="http://www.w3.org/2000/svg" width="820" height="410" viewBox="0 0 820 410"><rect width="820" height="410" fill="white"/><g font-family="sans-serif" fill="#172434"><text x="22" y="29" font-size="20" font-weight="bold">Paired seed contrasts and second-order response</text><text x="22" y="54" font-size="13">Held-out architecture, final-stage signed contrast MSE</text>';
 names.forEach((n,i)=>{const y=75+i*43,w=r.scores[n].mse/max*265;s+='<text x="22" y="'+(y+15)+'" font-size="13">'+n+'</text><rect x="135" y="'+y+'" width="'+w+'" height="20" fill="'+colors[i]+'"/><text x="'+(140+w)+'" y="'+(y+15)+'" font-size="12">'+r.scores[n].mse.toFixed(5)+'</text>'});
 s+='<text x="475" y="54" font-size="13">Best certified curvature by noise bound</text>';
 const etas=[...new Set(r.sweep.map(x=>x.eta))];etas.forEach((eta,i)=>{const v=Math.max(...r.sweep.filter(x=>x.eta===eta).map(x=>x.lower)),y=75+i*43,w=v/1.6*205;s+='<text x="475" y="'+(y+15)+'" font-size="12">'+eta.toExponential(0)+'</text><rect x="535" y="'+y+'" width="'+w+'" height="20" fill="#0072b2"/><text x="'+(540+w)+'" y="'+(y+15)+'" font-size="12">'+v.toFixed(4)+'</text>'});
 return s+'<text x="22" y="319" font-size="12">Real data: previously examined panel; three architectures; dependent seed pairs.</text><text x="22" y="339" font-size="12">Synthetic certificate: deterministic error bounds, zero realized noise; no LLM intervention.</text><text x="22" y="371" font-size="12">Both panels: lower MSE or higher certified curvature is better; distinct quantities.</text></g></svg>';
}
if(import.meta.url===new URL(process.argv[1],"file:").href){const input=JSON.parse(fs.readFileSync(new URL("../2026-12-04-sequential-personalization/input.json",import.meta.url)));const r=run(input);fs.writeFileSync(new URL("results.json",import.meta.url),JSON.stringify(r,null,2)+"\n");fs.writeFileSync(new URL("results.svg",import.meta.url),plot(r)+"\n");}
