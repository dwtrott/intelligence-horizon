"use strict";
const tasks=["AIME24","AIME25","AMC23","HMMT","MATH500"], methods=["persistence","historical","drift","common","proxy","mixed"];
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,clip=x=>Math.max(0,Math.min(1,x));
function rows(cells,d){return cells.flatMap(c=>tasks.map((task,j)=>({teacher:c.teacher,family:c.family,j,own:c.scores[d][j],other:mean(c.scores[d].filter((_,i)=>i!==j)),target:c.scores[d+1][j]})))}
function features(x,m){let a=[...tasks.slice(1).map((_,i)=>+(x.j===i+1)),x.own,x.own*x.own];if(m!=="common")a.push(x.other,x.other*x.other);if(m==="mixed")a.push(x.own*x.other,x.own*x.own*x.other);return a}
function fit(train,m){
 if(m==="persistence")return x=>x.own;
 if(m==="historical")return x=>mean(train.filter(y=>y.j===x.j).map(y=>y.target));
 if(m==="drift")return x=>clip(x.own+mean(train.filter(y=>y.j===x.j).map(y=>y.target-y.own)));
 let X=train.map(x=>features(x,m)),mu=X[0].map((_,j)=>mean(X.map(x=>x[j]))),sd=mu.map((v,j)=>Math.sqrt(mean(X.map(x=>(x[j]-v)**2)))||1),trans=x=>[1,...features(x,m).map((v,j)=>(v-mu[j])/sd[j])],A=train.map(trans),n=A[0].length;
 let mat=Array.from({length:n},(_,i)=>Array.from({length:n+1},(_,j)=>j===n?A.reduce((s,a,k)=>s+a[i]*(train[k].target-train[k].own),0):A.reduce((s,a)=>s+a[i]*a[j],0)+(i===j&&i>0?10:0)));
 for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(mat[j][i])>Math.abs(mat[k][i]))k=j;[mat[i],mat[k]]=[mat[k],mat[i]];let z=mat[i][i];if(Math.abs(z)<1e-12)throw Error("singular");for(let j=i;j<=n;j++)mat[i][j]/=z;for(let k=0;k<n;k++)if(k!==i){let z=mat[k][i];for(let j=i;j<=n;j++)mat[k][j]-=z*mat[i][j]}}
 let b=mat.map(a=>a[n]);return x=>clip(x.own+trans(x).reduce((s,v,i)=>s+v*b[i],0));
}
function forecast(train,test,m){let fs=[...new Set(train.map(x=>x.family))],res=fs.flatMap(f=>{let pred=fit(train.filter(x=>x.family!==f),m);return train.filter(x=>x.family===f).map(x=>x.target-pred(x))}),pred=fit(train,m);return test.map(x=>{let y=pred(x),p=(1+res.filter(e=>Math.abs(clip(y+e)-x.own)>=.05).length)/(res.length+2);return {prediction:y,probability:p}})}
function predict(cells){let lo=rows(cells,0),hi=rows(cells,1),families=[...new Set(cells.map(x=>x.family))].sort(),out=[];for(let f of families){let train=lo.filter(x=>x.family!==f),test=hi.filter(x=>x.family===f),p=Object.fromEntries(methods.map(m=>[m,forecast(train,test,m)]));test.forEach((x,i)=>out.push({...x,event:+(Math.abs(x.target-x.own)>=.05),forecasts:Object.fromEntries(methods.map(m=>[m,p[m][i]]))}))}return out}
function score(a,m){return {mse:mean(a.map(x=>(x.target-x.forecasts[m].prediction)**2)),brier:mean(a.map(x=>(x.event-x.forecasts[m].probability)**2)),logloss:mean(a.map(x=>{let p=x.forecasts[m].probability;return -x.event*Math.log(p)-(1-x.event)*Math.log1p(-p)}))}}
function run(archive){
 let cells=archive.cells,predictions=predict(cells),families=[...new Set(cells.map(x=>x.family))].sort(),changed=cells.map(c=>({...c,scores:[c.scores[0],c.scores[1],c.scores[2].map(x=>1-x)]})),mut=predict(changed);
 if(JSON.stringify(predictions.map(x=>x.forecasts))!==JSON.stringify(mut.map(x=>x.forecasts)))throw Error("destination mutation failure");
 let byFamily=Object.fromEntries(families.map(f=>[f,Object.fromEntries(methods.map(m=>[m,score(predictions.filter(x=>x.family===f),m)]))])),pooled=Object.fromEntries(methods.map(m=>[m,score(predictions,m)])),balanced=Object.fromEntries(methods.map(m=>[m,Object.fromEntries(["mse","brier","logloss"].map(k=>[k,mean(families.map(f=>byFamily[f][m][k]))]))]));
 let bootstrap={};for(let m of methods.filter(m=>m!=="mixed")){bootstrap[m]={};for(let k of ["mse","brier","logloss"]){let v=[];for(let a of families)for(let b of families)for(let c of families)for(let d of families)v.push(mean([a,b,c,d].map(f=>byFamily[f][m][k]-byFamily[f].mixed[k])));v.sort((a,b)=>a-b);bootstrap[m][k]=[v[Math.floor(.025*v.length)],v[Math.ceil(.975*v.length)-1]]}}
 function bounds(m,e){let lo=0,hi=0;for(let x of predictions){let a=x.forecasts[m].prediction,b=x.forecasts.mixed.prediction,w=1/families.length/predictions.filter(y=>y.family===x.family).length,L=clip(x.target-e),U=clip(x.target+e),d=y=>(a-b)*(a+b-2*y),dL=d(L),dU=d(U);lo+=w*Math.min(dL,dU);hi+=w*Math.max(dL,dU)}return [lo,hi]}
 let sensitivity=Object.fromEntries(["common","persistence"].map(m=>[m,[0,.005,.01,.02,.05].map(e=>({e,bounds:bounds(m,e)}))]));
 let alias=[1,Math.SQRT2,2,2*Math.SQRT2].map(t=>({t,normDifference:2*Math.exp(-.2*t)*Math.abs(Math.sin(Math.PI*t))}));
 return {inputBlob:archive.sourceBlob,predictions,events:predictions.filter(x=>x.event).length,mutations:predictions.length*methods.length,pooled,balanced,byFamily,bootstrap,sensitivity,alias};
}
function svg(r){
 let w=880,h=450,colors=["#84919e","#68798c","#9c8c69","#0072b2","#009e73","#d55e00"],metrics=["mse","brier","logloss"],labels=["Point MSE","Event Brier","Event log loss"];
 return '<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#243447"><text x="24" y="32" font-size="20" font-weight="bold">Marin: held-family AND held-dose transfer</text><text x="24" y="55" font-size="13">Train on 256→512; test 512→1024, no 1024 outcomes in any fit. Lower is better.</text>'+metrics.map((k,j)=>{let x=24+286*j,max=Math.max(...methods.map(m=>r.balanced[m][k]));return '<text x="'+x+'" y="94" font-size="15" font-weight="bold">'+labels[j]+'</text>'+methods.map((m,i)=>{let y=114+45*i,v=r.balanced[m][k];return '<text x="'+x+'" y="'+(y+12)+'" font-size="12">'+m+'</text><rect x="'+x+'" y="'+(y+17)+'" width="'+(204*v/max)+'" height="13" fill="'+colors[i]+'"/><text x="'+(x+210)+'" y="'+(y+28)+'" font-size="11">'+v.toFixed(k==="mse"?6:4)+'</text>'}).join("")}).join("")+'<text x="24" y="418" font-size="12">Family-balanced metrics; four teacher groups, 40 previously explored targets; not temporal dynamics.</text></g></svg>'
}
if(typeof module!=="undefined")module.exports={run,svg};
if(typeof require!=="undefined"&&require.main===module){const fs=require("node:fs"),a=JSON.parse(fs.readFileSync(process.argv[2]||__dirname+"/../2026-12-07-marin-dose-transfer/results.json","utf8")),r=run(a);fs.writeFileSync(__dirname+"/results.json",JSON.stringify(r,null,2));fs.writeFileSync(__dirname+"/summary.svg",svg(r))}
