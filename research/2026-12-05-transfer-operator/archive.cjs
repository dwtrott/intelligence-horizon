// Node >=18; node archive.cjs input.json outdir
function archive(r,plot){
 const methods=Object.keys(r.primary.metrics),files={"results.svg":plot(r)},summary={...r};
 for(const design of ["primary","secondary"]){
  const {folds,...rest}=r[design];summary[design]={...rest,folds:folds.map(({pred,...f})=>({...f,nForecasts:pred.length}))};
  for(let i=0;i<folds.length;i++){
   const f=folds[i],lines=["setting,target,source,pm,"+methods.join(",")];
   for(let j=0;j<f.pred.length;j+=methods.length){const p=f.pred.slice(j,j+methods.length),x=p[0];if(p.some((v,k)=>v.method!==methods[k]||v.setting!==x.setting||v.target!==x.target||v.source!==x.source||v.pm!==x.pm))throw Error("alignment");lines.push([x.setting,x.target,x.source,x.pm,...p.map(v=>v.prediction)].join(","))}
   files[`${design}-${i+1}.csv`]=lines.join("\n")+"\n";
  }
 }
 files["results.json"]=JSON.stringify(summary,null,2)+"\n";return files;
}
module.exports=archive;
if(require.main===module){const fs=require('fs'),path=require('path'),{compute,plot}=require('./run.cjs');const out=process.argv[3]||'.';fs.mkdirSync(out,{recursive:true});for(const [name,content] of Object.entries(archive(compute(JSON.parse(fs.readFileSync(process.argv[2],'utf8'))),plot)))fs.writeFileSync(path.join(out,name),content);}
