function analyze(i){
 const result=[];
 for(const dataset of ["math","mathvista"]){
 const f=i.files.find(f=>f.dataset===dataset&&f.kind==="allocation");
 const rows=f.csv.trim().split(/\r?\n/).slice(1).map(l=>{const [n,oracle,sc]=l.split(",").map(Number);return {n,oracle,sc,gap:oracle-sc}});
 const p=rows[0].oracle/100;
 const adaptive=i.files.find(f=>f.dataset===dataset&&f.kind==="adaptive_eval").csv.trim().split(/\r?\n/).slice(1).map(l=>{
  const v=l.match(/^(".*?"|[^,]*),(.*)$/);const a=v[2].split(",").map(Number);
  return {policy:v[1].replaceAll('"',''),accuracy:a[0],meanCost:a[1],meanRollouts:a[2],interpolatedFixed:a[7],gain:a[0]-a[7]};
 });
 result.push({dataset,rows,adaptive,homogeneousIndependentOracle32:100*(1-(1-p)**32),actualOracle32:rows.at(-1).oracle,actualDeployable32:rows.at(-1).sc});
 }
 return result;
}
module.exports={analyze};
if(require.main===module){const fs=require("node:fs");console.log(JSON.stringify(analyze(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),null,2));}
