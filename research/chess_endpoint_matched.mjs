import fs from 'node:fs';
function sensitivity(d){
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length, logit=y=>Math.log(Math.max(1e-6,Math.min(1-1e-6,y))/(1-Math.max(1e-6,Math.min(1-1e-6,y)))), sigmoid=z=>1/(1+Math.exp(-z)), ll=(y,p)=>-y*Math.log(p)-(1-y)*Math.log1p(-p);
 const data=d.forecasts, seeds=[...new Set(data.map(r=>r.seed))].sort(), rows=[];
 for(const seed of seeds){
  const tr=data.filter(r=>r.seed!==seed),te=data.filter(r=>r.seed===seed);
  const x=tr.map(r=>Math.log2(r.tokens)),xc=mean(x),sd=Math.sqrt(mean(x.map(v=>(v-xc)**2))),z=x.map(v=>(v-xc)/sd),y=tr.map(r=>logit(r.y)),a=mean(y),b=z.reduce((s,v,i)=>s+v*(y[i]-a),0)/(1+z.reduce((s,v)=>s+v*v,0));
  for(const r of te){const p=sigmoid(a+b*(Math.log2(r.tokens)-xc)/sd);rows.push({seed,arm:r.arm,y:r.y,p,delta:ll(r.y,p)-ll(r.y,r.p.tokens_loss)})}
 }
 const paired=seeds.map(seed=>mean(rows.filter(r=>r.seed===seed).map(r=>r.delta)));
 const loo=paired.map((_,i)=>mean(paired.filter((_,j)=>i!==j)));
 const err=rows.map(r=>r.p-r.y);let ece=0;for(let i=0;i<5;i++){const group=rows.filter(r=>Math.min(4,Math.floor(r.p*5))===i);if(group.length)ece+=group.length/rows.length*Math.abs(mean(group.map(r=>r.p-r.y)))}
 return {status:"post_hoc_matched_estimator_sensitivity",input_blob:"c32214164e333e0181ba1778d53ff046e78bc56d",logloss:mean(rows.map(r=>ll(r.y,r.p))),squared_error:mean(err.map(x=>x*x)),bias:mean(err),ece,incremental_loss_improvement:mean(paired),positive_pairs:paired.filter(x=>x>0).length,loo_range:[Math.min(...loo),Math.max(...loo)],rows}
}
console.log(JSON.stringify(sensitivity(JSON.parse(fs.readFileSync(process.argv[2],'utf8'))),null,2));
