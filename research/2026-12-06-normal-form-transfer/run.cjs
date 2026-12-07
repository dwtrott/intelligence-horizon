"use strict";
const fs = require("node:fs");
function run(tsv) {
  const data = tsv.trimEnd().split(/\r?\n/).slice(1).map(l => {
    const c=l.split("\t"); return {seed:Number(c[4]), step:Number(c[3]), x:Math.tanh(Number(c[1]))};
  });
  const seeds=[...new Set(data.map(r=>r.seed))].sort((a,b)=>a-b);
  const steps=[...new Set(data.map(r=>r.step))].sort((a,b)=>a-b);
  const X=seeds.map(s=>steps.map(t=>data.find(r=>r.seed===s&&r.step===t).x));
  if(seeds.length!==10||steps.length!==27||data.length!==270)throw Error("unexpected panel");
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
  const clip=x=>Math.max(-1,Math.min(1,x));
  function solve(A,b){
    A=A.map((r,i)=>[...r,b[i]]);
    for(let k=0;k<b.length;k++){
      let p=k; for(let j=k+1;j<b.length;j++)if(Math.abs(A[j][k])>Math.abs(A[p][k]))p=j;
      [A[k],A[p]]=[A[p],A[k]];
      const v=A[k][k];if(Math.abs(v)<1e-14)throw Error("singular");
      A[k]=A[k].map(t=>t/v);
      for(let j=0;j<b.length;j++)if(j!==k){const f=A[j][k];A[j]=A[j].map((t,i)=>t-f*A[k][i]);}
    }return A.map(r=>r[b.length]);
  }
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  function ridge(rows,nonlinear){
    const p=nonlinear?8:4;let A=Array.from({length:p},(_,i)=>Array.from({length:p},(_,j)=>i===j?0.01:0)),b=Array(p).fill(0);
    for(const r of rows){const z=r.f.slice(0,p);for(let i=0;i<p;i++){b[i]+=z[i]*(r.y-r.ref);for(let j=0;j<p;j++)A[i][j]+=z[i]*z[j];}}
    return solve(A,b);
  }
  function example(s,t,refSeeds) {
    const ref=k=>mean(refSeeds.map(j=>X[j][k]));
    const d=X[s][t]-ref(t),prev=X[s][t-1]-ref(t-1);
    const gap=Math.log1p(steps[t+1]-steps[t])/Math.log(10001);
    return {seed:seeds[s],origin:steps[t],target:steps[t+1],x:X[s][t],y:X[s][t+1],ref:ref(t+1),d,
      f:[1,d,prev,gap,d*d,d*prev,d*d*d,d*gap]};
  }
  const methods=["persistence","historical","reference","reference_deviation","additive","nonlinear"];
  const rows=[];
  for(let held=0;held<seeds.length;held++){
    const training=seeds.map((_,j)=>j).filter(j=>j!==held);
    for(let t=3;t<=25;t++){
      const train=[];
      for(const s of training)for(let k=1;k<t;k++)train.push(example(s,k,training.filter(j=>j!==s)));
      const add=ridge(train,false),non=ridge(train,true),hist=mean(train.map(r=>r.y));
      function pred(r){return [r.x,hist,r.ref,r.ref+r.d,r.ref+dot(r.f.slice(0,4),add),r.ref+dot(r.f,non)].map(clip)}
      const test=example(held,t,training),yp=pred(test);
      const residuals=methods.map((_,i)=>train.map(r=>r.y-pred(r)[i]));
      const event=Number(test.y-test.ref < -0.10);
      const prevalence=(train.filter(r=>r.y-r.ref < -0.10).length+1)/(train.length+2);
      for(let i=0;i<methods.length;i++){
        const prob=(residuals[i].filter(e=>e<test.ref-0.10-yp[i]).length+1)/(train.length+2);
        rows.push({seed:test.seed,origin:test.origin,target:test.target,y:test.y,ref:test.ref,event,method:methods[i],prediction:yp[i],probability:prob});
      }
      rows.push({seed:test.seed,origin:test.origin,target:test.target,y:test.y,ref:test.ref,event,method:"prevalence",prediction:null,probability:prevalence});
    }
  }
  function score(rs){return {n:rs.length,mse:rs[0].prediction===null?null:mean(rs.map(r=>(r.prediction-r.y)**2)),brier:mean(rs.map(r=>(r.probability-r.event)**2)),log:mean(rs.map(r=>-Math.log(r.event?r.probability:1-r.probability)))}}
  const all=[...methods,"prevalence"];
  const bySeed=Object.fromEntries(seeds.map(s=>[s,Object.fromEntries(all.map(m=>[m,score(rows.filter(r=>r.seed===s&&r.method===m))]))]));
  const aggregate=Object.fromEntries(all.map(m=>[m,score(rows.filter(r=>r.method===m))]));
  let state=20261206; const rand=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/2**32};
  const comparisons={};
  for(const comparator of ["persistence","historical","reference","reference_deviation","additive","prevalence"]){
    comparisons[comparator]={};
    for(const metric of ["mse","brier","log"]){
      if(comparator==="prevalence"&&metric==="mse")continue;
      const diffs=seeds.map(s=>bySeed[s][comparator][metric]-bySeed[s].nonlinear[metric]);
      const boot=Array.from({length:4000},()=>mean(seeds.map(()=>diffs[Math.floor(rand()*seeds.length)]))).sort((a,b)=>a-b);
      comparisons[comparator][metric]={mean:mean(diffs),interval:[boot[100],boot[3900]],leaveOneRange:[Math.min(...diffs.map((_,j)=>mean(diffs.filter((_,i)=>i!==j)))),Math.max(...diffs.map((_,j)=>mean(diffs.filter((_,i)=>i!==j))))],wins:diffs.filter(x=>x>0).length};
    }
  }
  // Fixed-product family. Numerical center jet from signed cubic difference in left coordinate.
  const a=.5,product=-.1,mu=1-product/(1-a),den=1+product/(1-a)**2;
  const theory=[];
  for(let i=0;i<=90;i++){
    const b=.2+i*.02,epsilon=product/b,v=b/(1-a),w=epsilon/(1-a);
    const cubic=-(1+w*v**3)/(3*den),h=1e-4;
    const f1=Math.tanh(mu*h+epsilon*v*h),f2=Math.tanh(b*h+a*v*h);
    const numerical=((f1-h)+w*(f2-v*h))/(den*h**3);
    theory.push({b,epsilon,mu,other:a+mu-1,cubic,numerical,closureBound:Math.abs(epsilon)});
  }
  // Fixed points: eliminate y via contraction y=tanh(a*y+b*x), then find mu for nonzero x.
  // At fixed x, mu=(atanh(x)-epsilon*y(x))/x.
  const branches=[];
  for(const b of [.5,1,2])for(let i=1;i<=70;i++){
    const x=i*.01,epsilon=product/b;let y=0;
    for(let k=0;k<100;k++)y=Math.tanh(a*y+b*x);
    const m=(Math.atanh(x)-epsilon*y)/x;
    const r1=Math.tanh(m*x+epsilon*y)-x,r2=Math.tanh(a*y+b*x)-y;
    branches.push({b,x,y,mu:m,residual:Math.max(Math.abs(r1),Math.abs(r2))});
  }
  return {source:"EleutherAI/pythia polypythias/data/training_maps.tsv",seeds,steps,events:rows.filter(r=>r.method==="reference"&&r.event).length,aggregate,bySeed,comparisons,theory,branches,rows};
}
if(require.main===module){const data=fs.readFileSync(process.argv[2],"utf8");fs.writeFileSync(process.argv[3]||"results.json",JSON.stringify(run(data),null,2)+"\n");}
module.exports={run};
