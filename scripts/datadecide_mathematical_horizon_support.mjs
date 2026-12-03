// node scripts/datadecide_mathematical_horizon_support.mjs gate.json compile_results.py
import fs from 'node:fs';
const support=(gate,source)=>{
 const dict=n=>Object.fromEntries([...source.match(new RegExp(n+"\\s*=\\s*\\{([\\s\\S]*?)\\}"))[1].matchAll(/'([^']+)'\s*:\s*(\d+)/g)].map(m=>[m[1],Number(m[2])]));
 const params=dict("model_to_params"),batch=dict("model_to_batch"),seq=Number(source.match(/sequence_length\s*=\s*(\d+)/)[1]);
 const bySize={},byCorpus={},byCorpusSize={},details=[];
 for(const r of gate.details){
  const factor=batch[r.size]*seq/params[r.size];if(!Number.isFinite(factor))throw Error(r.size);
  const s=r.matchedSteps,pairs=[];let early=0,late=0;
  for(let i=4;i<s.length;i++){
   let j=i+1;while(j<s.length&&(s[j]-s[i])*factor<10)j++;
   if(j===s.length||(s[j]-s[i])*factor>12)continue;
   let role=s[j]*factor<=50?"early":s[i]*factor>=50?"late":"gap";
   pairs.push({origin:s[i],destination:s[j],history:s.slice(i-4,i+1),horizon:(s[j]-s[i])*factor,role});
   early+=Number(role==="early");late+=Number(role==="late");
  }
  const update=(obj,k)=>{const z=obj[k]??={runs:0,earlyRuns:0,lateRuns:0,earlyOrigins:0,lateOrigins:0};z.runs++;z.earlyRuns+=Number(early>0);z.lateRuns+=Number(late>0);z.earlyOrigins+=early;z.lateOrigins+=late};
  update(bySize,r.size);update(byCorpus,r.corpus);update(byCorpusSize,r.corpus+"|"+r.size);
  details.push({key:r.key,group:r.group,early,late,pairs});
 }
 const totals=Object.values(bySize).reduce((a,v)=>{for(const k of Object.keys(v))a[k]=(a[k]??0)+v[k];return a},{});
 return {params,batch,seq,totals,bySize,byCorpus,byCorpusSize,details};
};
console.log(JSON.stringify(support(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),fs.readFileSync(process.argv[3],'utf8')),null,2));
