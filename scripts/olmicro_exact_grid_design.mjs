// Node >=18, no dependencies. Metadata only. node scripts/olmicro_exact_grid_design.mjs
import {readFileSync,writeFileSync} from 'node:fs';
const inventory=JSON.parse(readFileSync('results/olmicro_recipe_inventory.json','utf8'));
const endpoints={'275m':161186,'450m':179814,'810m':269926,'1.4b':308433,'2.7b':604266};
const data=inventory.pretrain.map(r=>({size:r.size,delta:r.scheduled_eval_token_interval,step:r.tokens_per_step,end:endpoints[r.size],n:Math.floor(endpoints[r.size]/inventory.interval),source:'https://huggingface.co/allenai/olmicro-'+r.size+'-base'}));
const gcd=(a,b)=>b?gcd(b,a%b):a,lcm=(a,b)=>a/gcd(a,b)*b;
const subsets=[];
for(let mask=1;mask<2**data.length;mask++){
 const group=data.filter((_,i)=>mask&(1<<i));
 if(group.length<2)continue;
 const H=group.reduce((h,r)=>lcm(h,r.delta),1);
 const runs=group.map(r=>{
  const stride=H/r.delta, dense=[],aligned=[];
  if(!Number.isInteger(stride))throw Error('nonintegral stride');
  for(let i=1+4*stride;i+stride<=r.n;i++){
   const row={origin:i*inventory.interval,origin_tokens:i*r.delta,history:Array.from({length:5},(_,j)=>(i-(4-j)*stride)*inventory.interval),destination:(i+stride)*inventory.interval};
   if(row.history[0]<=0||row.history[4]!==row.origin||row.destination>r.end)throw Error('invalid coordinates');
   dense.push(row); if(i%stride===0)aligned.push(row);
  }
  return {size:r.size,stride,dense,aligned};
 });
 const shared=runs[0].aligned.map(r=>r.origin_tokens).filter(t=>runs.every(r=>r.aligned.some(o=>o.origin_tokens===t)));
 // independent count identity
 if(shared.length!==Math.max(0,Math.min(...group.map(r=>Math.floor(r.n*r.delta/H)))-5))throw Error('count identity failed');
 subsets.push({sizes:group.map(r=>r.size),H,runs,shared});
}
const selected=subsets.filter(x=>x.shared.length).sort((a,b)=>b.sizes.length-a.sizes.length||a.H-b.H||a.sizes.join().localeCompare(b.sizes.join()))[0];
const [v,a]=[[26,-27,-40,-13,54],[2,-1,-2,-1,2]];
const x=[-4,-3,-2,-1,0];
const dot=(u,w)=>u.reduce((s,z,i)=>s+z*w[i],0);
for(const [w,den,target] of [[v,70,[0,1,0]],[a,7,[0,0,1]]]){
 if(dot(w,x.map(()=>1))!==target[0]*den||dot(w,x)!==target[1]*den||dot(w,x.map(t=>t*t))!==2*target[2]*den)throw Error('moment failure');
 // LS weights must belong to column span of quadratic design: third differences vanish.
 for(let i=0;i<2;i++)if(w[i+3]-3*w[i+2]+3*w[i+1]-w[i]!==0)throw Error('normal equation failure');
}
const l1=w=>w.reduce((s,z)=>s+Math.abs(z),0);
const noise=selected.runs.map(r=>({size:r.size,matched_velocity:l1(v)/70,matched_acceleration:l1(a)/7,native_velocity:l1(v)*r.stride/70,native_acceleration:l1(a)*r.stride**2/7}));
const split=selected.runs.map(r=>{
 const n=data.find(d=>d.size===r.size).n,cutoff=Math.floor(2*n/3)*inventory.interval,held=r.size===selected.sizes.at(-1);
 const partition=rows=>({fit:held?[]:rows.filter(o=>o.destination<=cutoff),late:held?[]:rows.filter(o=>o.history[0]>cutoff),size_holdout:held?rows:[]});
 return {size:r.size,cutoff,aligned:partition(r.aligned),dense:partition(r.dense)};
});
const out={status:'scheduled geometry only; no observed numerical histories',data,subsets,selected_sizes:selected.sizes,H:selected.H,shared:selected.shared,weights:{velocity:{numerators:v,denominator:70},acceleration:{numerators:a,denominator:7}},noise,split};
writeFileSync(process.argv[2]||'olmicro_exact_grid_design.json',JSON.stringify(out,null,2)+'\n');
console.log(JSON.stringify({subsets:subsets.length,feasible:subsets.filter(s=>s.shared.length).length,selected:selected.sizes,H:selected.H,shared:selected.shared,runs:selected.runs.map(r=>({size:r.size,dense:r.dense.length,aligned:r.aligned.length})),noise,split:split.map(r=>({size:r.size,cutoff:r.cutoff,aligned:Object.fromEntries(Object.entries(r.aligned).map(([k,v])=>[k,v.length])),dense:Object.fromEntries(Object.entries(r.dense).map(([k,v])=>[k,v.length]))}))},null,2));
