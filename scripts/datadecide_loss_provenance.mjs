// Node >=18. Usage: node scripts/datadecide_loss_provenance.mjs loss.csv matched_runs.json > audit.json
import fs from 'node:fs';
function audit(csvText, mapText) {
 const lines=csvText.trimEnd().split(/\r?\n/), header=lines.shift().split(",");
 if(header.length!==13||header[0]!=="group"||header[1]!=="step")throw Error("unexpected schema");
 const sources=JSON.parse(mapText), groups=new Map(), modelPaths=new Map();
 const add=(m,k,v)=>{if(!m.has(k))m.set(k,new Set());m.get(k).add(v)};
 for(const [path,entry] of Object.entries(sources)){
  add(modelPaths,entry.model_name,path);
  for(const run of entry.runs){
   if(!groups.has(run.group))groups.set(run.group,{paths:new Set(),runs:new Set(),names:new Set()});
   const g=groups.get(run.group);g.paths.add(path);g.runs.add(run.project+"/"+run.run_id);g.names.add(entry.model_name);
  }
 }
 const rows=new Map(); let invalidStep=0,invalidFields=0,completeRows=0;
 for(const line of lines){
  const a=line.split(","); if(a.length!==header.length)throw Error("CSV field count");
  const [g,step,...v]=a; const s=Number(step), valid=step.trim()!==""&&Number.isSafeInteger(s)&&s>=0;
  if(!valid)invalidStep++;
  const z=v.map(x=>x.trim()!==""&&Number.isFinite(Number(x))&&Number(x)>0?Number(x):null);
  invalidFields+=z.filter(x=>x===null).length;
  const complete=valid&&z.every(x=>x!==null);if(complete)completeRows++;
  if(!rows.has(g))rows.set(g,{keys:new Map(),bad:0});const r=rows.get(g);
  if(!complete)r.bad++;
  if(!valid)continue;
  if(!r.keys.has(s))r.keys.set(s,[]);r.keys.get(s).push(z);
 }
 let duplicateKeys=0,duplicateExtraRows=0,conflictKeys=0,duplicateGroups=0,conflictGroups=0,unmapped=0,multiPath=0,multiRun=0,nonUniqueName=0,eligible=0,six=0,eligibleCheckpoints=0;
 const byScale={}, details=[];
 for(const [name,r] of [...rows].sort((a,b)=>a[0].localeCompare(b[0],"en"))){
  let dup=0,conf=0;
  for(const v of r.keys.values())if(v.length>1){dup++;duplicateExtraRows+=v.length-1;if(header.slice(2).some((_,i)=>new Set(v.map(x=>x[i]).filter(x=>x!==null)).size>1))conf++}
  duplicateKeys+=dup;conflictKeys+=conf;if(dup)duplicateGroups++;if(conf)conflictGroups++;
  const g=groups.get(name);if(!g)unmapped++;if(g&&g.paths.size!==1)multiPath++;if(g&&g.runs.size!==1)multiRun++;
  const uniqueName=g&&g.names.size===1&&modelPaths.get([...g.names][0]).size===1;
  if(g&&!uniqueName)nonUniqueName++;
  const ok=!!g&&g.paths.size===1&&g.runs.size===1&&uniqueName&&r.bad===0&&dup===0;
  const model=g&&g.names.size===1?[...g.names][0]:null;
  const scale=model?.match(/-(\d+[MB])-\d+$/)?.[1]??"unresolved";
  if(ok){eligible++;eligibleCheckpoints+=r.keys.size;if(r.keys.size>=6)six++;byScale[scale]??={groups:0,sixPlus:0,checkpoints:0};byScale[scale].groups++;byScale[scale].checkpoints+=r.keys.size;if(r.keys.size>=6)byScale[scale].sixPlus++}
  details.push({group:name,model,scale,checkpoints:r.keys.size,incompleteRows:r.bad,duplicateKeys:dup,conflictKeys:conf,paths:g?.paths.size??0,runs:g?.runs.size??0,uniqueName:!!uniqueName,eligible:ok});
 }
 return {rows:lines.length,validationColumns:header.slice(2),checkpointPaths:Object.keys(sources).length,mappedGroups:groups.size,lossGroups:rows.size,completeRows,invalidStep,invalidFields,duplicateKeys,duplicateExtraRows,conflictKeys,duplicateGroups,conflictGroups,unmapped,multiPath,multiRun,nonUniqueName,eligible,sixPlus:six,eligibleCheckpoints,byScale,details};
}
const result=audit(fs.readFileSync(process.argv[2],'utf8'),fs.readFileSync(process.argv[3],'utf8'));
console.log(JSON.stringify({upstream:{commit:"68abc496587935b7211e9894206e78f15d535832",csvBlob:"e71f26c1f45c3d89e6b90582ace7ffa22599f770",mapBlob:"19d7728fc878c92ca13a526d6a06d836b9569864"},...result},null,2));
