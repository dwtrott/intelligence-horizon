function aggregate(archives){
 const names=archives[0].names,sizes=archives.map(a=>a.bySize[0].s),origins=archives[0].origins,all=archives.flatMap(a=>a.forecasts);
 if(all.length!==13400||new Set(all.map(r=>r.slice(0,4).join('/'))).size!==all.length||all.some(r=>r.length!==17||r.slice(8).some(v=>!(v>0&&v<1))))throw Error('invalid forecast archive');
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
 function score(a){return Object.fromEntries(names.map((n,k)=>[n,{brier:mean(a.map(r=>(r[7]-r[8+k])**2)),log:mean(a.map(r=>-Math.log(r[7]?r[8+k]:1-r[8+k])))}]))}
 const pooled=score(all),bySize=sizes.map(s=>({s,scores:score(all.filter(r=>r[0]===s))})),byOrigin=origins.map(o=>({o,scores:score(all.filter(r=>r[2]===o))})),leaveSeed=[1,3,5,7,9].map(s=>({s,scores:score(all.filter(r=>!r[1].split(':').includes(String(s))))})),contrasts={};
 let seed=20261207,rng=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 for(let k of ['common_cal','proxy_cal','common_raw','proxy_raw'])for(let metric of ['log','brier']){let other=k.endsWith('_cal')?'mixed_cal':'mixed_raw',d=bySize.map(r=>r.scores[k][metric]-r.scores[other][metric]),bs=Array.from({length:4000},()=>mean(d.map(()=>d[Math.floor(rng()*d.length)]))).sort((a,b)=>a-b);contrasts[k+'_'+metric]={difference:mean(d),range:[bs[100],bs[3899]],bySize:d,leaveSize:d.map((_,i)=>mean(d.filter((_,j)=>j!==i)))}}
 let maxScoreDiff=0;for(let a of archives){let s=score(a.forecasts);for(let k of names)for(let metric of ['log','brier'])maxScoreDiff=Math.max(maxScoreDiff,Math.abs(s[k][metric]-a.pooled[k][metric]));}
 if(maxScoreDiff>1e-12)throw Error('score mismatch');
 const diagnostics=archives.flatMap(a=>a.diagnostics),iters=diagnostics.flatMap(d=>d.fit.map(v=>v[0]));
 return {names,sizes,origins,n:all.length,events:all.reduce((s,r)=>s+r[7],0),pointMSE:{persistence:mean(all.map(r=>(r[6]-r[4])**2)),historical:mean(all.map(r=>(r[6]-r[5])**2))},pooled,bySize,byOrigin,leaveSeed,contrasts,audit:{uniqueRows:all.length,probabilitiesInOpenUnitInterval:true,maxScoreDiff,mutation:archives.map(a=>({size:a.bySize[0].s,...a.mutation})),fitCount:iters.length,iterationLimitCount:iters.filter(v=>v===12).length,maxIterations:Math.max(...iters)}}
}
module.exports={aggregate};
if(require.main===module){const fs=require('node:fs'),{plot}=require('./run.cjs');let r=aggregate([14,31,70,160,410].map(s=>JSON.parse(fs.readFileSync('size-'+s+'.json','utf8'))));fs.writeFileSync('summary.json',JSON.stringify(r,null,2)+'\n');fs.writeFileSync('summary.svg',plot(r));}
