// Node >=18: node scripts/datadecide_prior_split_support.mjs
import fs from 'node:fs';
function support(j,coverage){
 const cohort={C4:"c4","Dolma1.7":"dolma17","DCLM-Baseline":"DCLM-baseline"};
 const out={};
 for(const [label,prefix] of Object.entries(cohort)){
  const a=j.details.filter(r=>new RegExp("^"+prefix+"-\\d+[MB]-5xC(?:-\\d+)?$").test(r.group));
  const b=a.filter(r=>r.eligible&&r.checkpoints>=6);
  // Original upstream evaluation removes the short 1B auxiliary seeds 14 and 15.
  const c=b.filter(r=>!/-1B-5xC-(14|15)$/.test(r.group));
  const priorSizes=Object.keys(coverage).filter(k=>k.startsWith(label+":")).map(k=>k.split(":")[1]);
  const d=c.filter(r=>priorSizes.includes(r.scale));
  out[label]={lossGroups:a.length,sixPlus:b.length,afterShort1BExclusion:c.length,oldOriginSizeCandidates:d.length,candidateGroups:d.map(r=>r.group),candidateSizes:[...new Set(d.map(r=>r.scale))].sort()};
 }
 const trainSizes=[...new Set([...out.C4.candidateSizes,...out["Dolma1.7"].candidateSizes])].sort();
 const testSizes=out["DCLM-Baseline"].candidateSizes;
 return {cohorts:out,trainSizes,testSizes,overlap:trainSizes.filter(s=>testSizes.includes(s)),warning:"Upper bound from group names and previously archived corpus-size coverage, not a seed/step join; no new score inspected by this calculation."};
}
console.log(JSON.stringify(support(JSON.parse(fs.readFileSync('results/datadecide_loss_provenance.json')),JSON.parse(fs.readFileSync('results/ci_datadecide_external.json')).coverage),null,2));
