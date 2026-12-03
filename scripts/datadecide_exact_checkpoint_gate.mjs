// Node >=18; args: weka_paths.jsonl matched_runs_by_s3.json perplexity_metrics_by_group.csv upload_eval.py
import fs from 'node:fs';
const audit=(inventory,map,csv,upload)=>{
 const nameMap=Object.fromEntries([...upload.match(/DATA_NAME_CLEAN\s*=\s*\{([\s\S]*?)\}/)[1].matchAll(/"([^"]+)"\s*:\s*"([^"]+)"/g)].map(x=>[x[1],x[2]]));
 const seedMap={6198:"default",14:"small aux 2",15:"small aux 3",4:"large aux 2",5:"large aux 3"};
 const normCorpus=c=>c==="baseline"?"dolma17":c;
 const normSeed=s=>s==null||Number(s)===2?6198:Number(s);
 const raw=inventory.trim().split(/\r?\n/).map(JSON.parse), mapping=JSON.parse(map), loss=new Map(), names=new Map(), groupPaths=new Map();
 const add=(m,k,v)=>{if(!m.has(k))m.set(k,new Set());m.get(k).add(v)};
 for(const [path,e] of Object.entries(mapping)){add(names,e.model_name,path);for(const r of e.runs)add(groupPaths,r.group,path)}
 const lines=csv.trimEnd().split(/\r?\n/);const header=lines.shift().split(",");if(header.length!==13||header[0]!=="group"||header[1]!=="step")throw Error("schema");
 for(const line of lines){const [g,s,...v]=line.split(",");if(!loss.has(g))loss.set(g,{steps:new Set(),bad:false});const l=loss.get(g);let step=Number(s);if(!s||!Number.isSafeInteger(step)||step<0||l.steps.has(step)||v.length!==11||v.some(x=>!x||!Number.isFinite(Number(x))||Number(x)<=0))l.bad=true;l.steps.add(step)}
 const inventoryPaths=new Map(), keys=new Map(), parsed=[], rejected={};const bump=k=>rejected[k]=(rejected[k]||0)+1;
 for(const r of raw){
  const path=r.checkpoints_location.replace(/^weka:\/\/oe-eval-default\//,"s3://");add(inventoryPaths,path,r.model_name);
  const m=path.split("/").pop().match(/^(.*)-(\d+[MB])-(\d+xC)(?:-(\d+))?$/),a=r.model_name.match(/^(.*)-(\d+[MB])-(\d+)$/);
  if(!m||!a){bump("unparseable");continue}
  const corpus=normCorpus(m[1]),size=m[2],schedule=m[3],seed=normSeed(m[4]),key=JSON.stringify([nameMap[corpus]??corpus,size,seedMap[seed]??seed,schedule]);
  add(keys,key,path);
  if(normCorpus(a[1])!==corpus||a[2]!==size||normSeed(a[3])!==seed){bump("alias_mismatch");continue}
  if(!nameMap[corpus]||!seedMap[seed]||schedule!=="5xC"||(size==="1B"&&[14,15].includes(seed))){bump("excluded_corpus_seed_schedule");continue}
  const steps=r.revisions.map(x=>/^step(\d+)-unsharded-hf$/.exec(x)).map(x=>x?Number(x[1]):null);
  if(steps.some(x=>x===null||!Number.isSafeInteger(x))||new Set(steps).size!==steps.length){bump("invalid_revisions");continue}
  parsed.push({path,key,model:r.model_name,steps:steps.sort((a,b)=>a-b),corpus:nameMap[corpus],size,seed:seedMap[seed],schedule});
 }
 const details=[], bySize={},byCorpus={},byCorpusSize={};let eligible=0,totalMatched=0,totalLoss=0,atLeast6=0,totalWeight=0;
 for(const r of parsed){
  if(inventoryPaths.get(r.path).size!==1||keys.get(r.key).size!==1){bump("canonical_collision");continue}
  const e=mapping[r.path];if(!e||e.model_name!==r.model||names.get(e.model_name).size!==1){bump("mapping_mismatch");continue}
  const ids=new Set(e.runs.map(x=>x.project+"/"+x.run_id)),groups=new Set(e.runs.map(x=>x.group));
  if(ids.size!==1||groups.size!==1){bump("multiple_run_or_group");continue}
  const group=[...groups][0],l=loss.get(group);
  if(groupPaths.get(group).size!==1||!l||l.bad){bump("loss_gate");continue}
  const match=r.steps.filter(s=>l.steps.has(s)),weight=r.steps.length,lossCount=l.steps.size;
  eligible++;totalMatched+=match.length;totalLoss+=lossCount;totalWeight+=weight;if(match.length>=6)atLeast6++;
  const update=(obj,k)=>{const x=obj[k]??={paths:0,matched:0,sixPlus:0,zero:0};x.paths++;x.matched+=match.length;x.sixPlus+=Number(match.length>=6);x.zero+=Number(!match.length)};
  update(bySize,r.size);update(byCorpus,r.corpus);update(byCorpusSize,r.corpus+"|"+r.size);
  details.push({...r,group,weightCount:weight,lossCount,matchedSteps:match,lossOffGrid:lossCount-match.length});
 }
 if(eligible+Object.values(rejected).reduce((a,b)=>a+b,0)!==raw.length)throw Error("accounting");
 return {inventoryRows:raw.length,uniqueInventoryPaths:inventoryPaths.size,canonicalKeys:keys.size,lossGroups:loss.size,eligible,totalMatched,totalLoss,totalWeight,lossOffGrid:totalLoss-totalMatched,atLeast6,zero:details.filter(r=>!r.matchedSteps.length).length,rejected,bySize,byCorpus,byCorpusSize,details};
};
console.log(JSON.stringify(audit(...process.argv.slice(2).map(p=>fs.readFileSync(p,'utf8'))),null,2));
