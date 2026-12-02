import fs from 'node:fs';
function endpoint(csv){
 const assert=(b,m)=>{if(!b)throw Error(m)};
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length, clip=y=>Math.max(1e-6,Math.min(1-1e-6,y)), logit=y=>Math.log(clip(y)/(1-clip(y))), sigmoid=z=>1/(1+Math.exp(-z));
 const ll=(y,p)=>-y*Math.log(p)-(1-y)*Math.log1p(-p);
 const [header,...lines]=csv.trim().split(/\r?\n/);
 assert(header==="arm,seed,pretraining_tokens,validation_loss,rl_slope_per_log10_update,pass_at_1_update_60,model_elapsed_seconds,run_id","schema");
 const rows=lines.map(l=>{const [arm,seed,tokens,loss,,y]=l.split(",");return {arm,seed,tokens:+tokens,loss:+loss,y:+y}});
 const seeds=[...new Set(rows.map(r=>r.seed))].sort();
 assert(rows.length===16&&seeds.length===8&&rows.every(r=>[r.tokens,r.loss,r.y].every(Number.isFinite)&&r.y>=0&&r.y<=1&&r.tokens>0),"rows");
 assert(seeds.every(s=>["short","long"].every(a=>rows.filter(r=>r.seed===s&&r.arm===a).length===1)),"pairs");
 function ridge(train,test,features){
   const x=r=>features.map(k=>k==="tokens"?Math.log2(r.tokens):r.loss);
   const xs=train.map(x), center=features.map((_,j)=>mean(xs.map(v=>v[j]))), scale=features.map((_,j)=>Math.sqrt(mean(xs.map(v=>(v[j]-center[j])**2))));
   assert(scale.every(s=>s>0),"scale");
   const z=r=>x(r).map((v,j)=>(v-center[j])/scale[j]);
   const X=train.map(z), ys=train.map(r=>logit(r.y)), ybar=mean(ys), k=features.length;
   const gram=Array.from({length:k},(_,i)=>Array.from({length:k},(_,j)=>X.reduce((s,v)=>s+v[i]*v[j],0)+(i===j?1:0)));
   const rhs=Array.from({length:k},(_,i)=>X.reduce((s,v,j)=>s+v[i]*(ys[j]-ybar),0));
   const beta=k===1?[rhs[0]/gram[0][0]]:(()=>{const [[a,b],[c,d]]=gram,det=a*d-b*c;assert(det>0,"det");return [(d*rhs[0]-b*rhs[1])/det,(a*rhs[1]-c*rhs[0])/det]})();
   assert(beta.every((v,i)=>Math.abs(gram[i].reduce((s,g,j)=>s+g*beta[j],0)-rhs[i])<1e-10),"normal equations");
   return test.map(r=>sigmoid(ybar+z(r).reduce((s,v,j)=>s+v*beta[j],0)));
 }
 const forecasts=[];
 for(const seed of seeds){
  const train=rows.filter(r=>r.seed!==seed),hold=rows.filter(r=>r.seed===seed);
  assert(train.length===14&&hold.length===2,"fold");
  const test=hold.map(({arm,seed,tokens,loss})=>({arm,seed,tokens,loss}));
  const a=ridge(train,test,["loss"]), b=ridge(train,test,["tokens","loss"]);
  for(let i=0;i<hold.length;i++){
   const r=hold[i];forecasts.push({...r,p:{mean:mean(train.map(r=>r.y)),tokens:mean(train.filter(t=>t.arm===r.arm).map(t=>t.y)),loss:a[i],tokens_loss:b[i]}});
  }
 }
 const names=Object.keys(forecasts[0].p),metrics={},contrasts={};
 for(const m of names){
  const errors=forecasts.map(r=>r.p[m]-r.y);
  let ece=0;for(let i=0;i<5;i++){const group=forecasts.filter(r=>Math.min(4,Math.floor(r.p[m]*5))===i);if(group.length)ece+=group.length/forecasts.length*Math.abs(mean(group.map(r=>r.p[m]-r.y)))}
  metrics[m]={logloss:mean(forecasts.map(r=>ll(r.y,r.p[m]))),squared_error:mean(errors.map(x=>x*x)),bias:mean(errors),ece};
 }
 for(const [a,b] of [["mean","tokens"],["tokens","loss"],["tokens","tokens_loss"]]){
  const paired=seeds.map(seed=>({seed,delta:mean(forecasts.filter(r=>r.seed===seed).map(r=>ll(r.y,r.p[a])-ll(r.y,r.p[b])))}));
  const d=paired.map(r=>r.delta), loo=d.map((_,i)=>mean(d.filter((_,j)=>i!==j)));
  contrasts[a+"->"+b]={mean:mean(d),positive:d.filter(x=>x>0).length,loo_range:[Math.min(...loo),Math.max(...loo)],paired};
 }
 return {input_blob:"9a0df2298676d54423d851a09d67ad20cc2c41dc",n:forecasts.length,metrics,contrasts,forecasts};
}
console.log(JSON.stringify(endpoint(fs.readFileSync(process.argv[2],'utf8')),null,2));
