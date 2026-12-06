function compute(input){
 const rows=input.rows, settings=rows[0].settings.map(s=>s.setting).sort(),family=s=>s.includes("t5")?"T5":s.includes("gpt2")?"GPT2":"RoBERTa", families=[...new Set(settings.map(family))],tasks=[...new Set(rows.flatMap(r=>[r.source,r.target]))].sort(), n=tasks.length,ix=Object.fromEntries(tasks.map((t,i)=>[t,i]));
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length,clip=p=>Math.max(0,Math.min(1,p)),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
 function fold(a,b){let h=2166136261;for(const c of [a,b].sort().join("|"))h=Math.imul(h^c.charCodeAt(0),16777619);return (h>>>0)%5}
 const edges=rows.map(r=>({i:ix[r.target],j:ix[r.source],target:r.target,source:r.source,fold:fold(r.target,r.source),y:Object.fromEntries(r.settings.map(s=>[s.setting,s.pm]))}));
 if(edges.length!==441||settings.length!==7)throw Error("unexpected input");
 const lookup=new Map(edges.map((r,k)=>[r.i*n+r.j,k]));
 function solve(A,b){A=A.map((r,i)=>[...r,b[i]]);const d=b.length;for(let i=0;i<d;i++){let p=i;for(let j=i+1;j<d;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];const z=A[i][i];if(Math.abs(z)<1e-12)throw Error("singular");for(let k=i;k<=d;k++)A[i][k]/=z;for(let j=0;j<d;j++)if(j!==i){const v=A[j][i];for(let k=i;k<=d;k++)A[j][k]-=v*A[i][k]}}return A.map(r=>r[d])}
 function ridge(X,y){const d=X[0].length,mu=Array.from({length:d},(_,j)=>mean(X.map(x=>x[j]))),sd=mu.map((m,j)=>Math.sqrt(mean(X.map(x=>(x[j]-m)**2)))||1),ym=mean(y),Z=X.map(x=>x.map((v,j)=>(v-mu[j])/sd[j]));const A=Array.from({length:d},(_,i)=>Array.from({length:d},(_,j)=>Z.reduce((s,z)=>s+z[i]*z[j],0)+(i===j?1:0))),b=mu.map((_,i)=>Z.reduce((s,z,k)=>s+z[i]*(y[k]-ym),0)),w=solve(A,b);return x=>clip(ym+dot(w,x.map((v,j)=>(v-mu[j])/sd[j])))}
 const methods=["zero","global_history","pair_history","calibration_mean","common_driver","two_hop"];
 function forecast(s,f,flip=false){
   const train=settings.filter(t=>family(t)!==family(s)),history=edges.map(r=>mean(train.map(t=>r.y[t]))),hg=mean(history),g=edges.filter(r=>r.fold!==f&&r.fold!==(f+1)%5),fit=edges.filter(r=>r.fold===(f+1)%5),test=edges.filter(r=>r.fold===f);
   const y=r=>flip&&r.fold===f?1-r.y[s]:r.y[s],gm=mean(g.map(y));
   const avg=(arr)=>arr.length?mean(arr):gm, tm=tasks.map((_,i)=>avg(g.filter(r=>r.i===i).map(y))),sm=tasks.map((_,j)=>avg(g.filter(r=>r.j===j).map(y)));
   const a=Array(n).fill(0),b=Array(n).fill(0);
   for(let k=0;k<80;k++){for(let i=0;i<n;i++){const v=g.filter(r=>r.i===i).map(r=>y(r)-gm-b[r.j]);a[i]=v.length?mean(v):0}for(let j=0;j<n;j++){const v=g.filter(r=>r.j===j).map(r=>y(r)-gm-a[r.i]);b[j]=v.length?mean(v):0}}
   const R=new Map(g.map(r=>[r.i*n+r.j,y(r)-gm-a[r.i]-b[r.j]]));
   function features(r,hop){const x=tm[r.i],z=sm[r.j],k=lookup.get(r.i*n+r.j),rev=lookup.get(r.j*n+r.i),v=[x,z,x*x,z*z,x*z,history[k],rev===undefined?hg:history[rev]];
     if(hop){let p=[];for(let l=0;l<n;l++){const u=R.get(r.i*n+l),v=R.get(l*n+r.j);if(u!==undefined&&v!==undefined)p.push(u*v)}v.push(p.length?mean(p):0,p.length?mean(p.map(Math.abs)):0,p.length/n)}return v}
   const c=ridge(fit.map(r=>features(r,false)),fit.map(y)),h=ridge(fit.map(r=>features(r,true)),fit.map(y));
   return test.map(r=>({setting:s,family:family(s),fold:f,target:r.target,source:r.source,pm:y(r),p:[0,hg,history[lookup.get(r.i*n+r.j)],gm,c(features(r,false)),h(features(r,true))].map(clip)}))
 }
 const predictions=settings.flatMap(s=>Array.from({length:5},(_,f)=>forecast(s,f)).flat());
 let mutation=0;for(const s of settings){const p=forecast(s,0),q=forecast(s,0,true);p.forEach((r,i)=>r.p.forEach((v,j)=>mutation=Math.max(mutation,Math.abs(v-q[i].p[j]))))}
 if(mutation!==0||predictions.length!==3087)throw Error("audit");
 function score(p){return Object.fromEntries(methods.map((m,j)=>[m,{mse:mean(p.map(r=>(r.pm-r.p[j])**2)),log:mean(p.map(r=>{let x=Math.max(.01,Math.min(.99,r.p[j]));return -r.pm*Math.log(x)-(1-r.pm)*Math.log(1-x)})),brier:mean(p.map(r=>(r.pm-r.p[j])**2+r.pm*(1-r.pm)))}]))}
 const byFamily=Object.fromEntries(families.map(f=>[f,score(predictions.filter(r=>r.family===f))])),bySetting=Object.fromEntries(settings.map(s=>[s,score(predictions.filter(r=>r.setting===s))])),metrics=score(predictions),sensitivity=Object.fromEntries(methods.slice(0,-1).map(m=>{const v=families.map(f=>{const x=score(predictions.filter(r=>r.family!==f));return x[m].mse-x.two_hop.mse});return[m,[Math.min(...v),Math.max(...v)]]}));
 // bounded synthetic map F_1=tanh(.8x+gamma*x*y), F_2=tanh(.8y), at origin.
 const synthetic=[];for(const gamma of [0,.2,.8,-.8])for(const h of [.1,.03,.01,.003,.001]){const f=(x,y)=>Math.tanh(.8*x+gamma*x*y),D=(f(h,h)-f(h,-h)-f(-h,h)+f(-h,-h))/(4*h*h);synthetic.push({gamma,h,mixed:D,error:Math.abs(D-gamma),jacobianCross:0,spectralRadius:.8})}
 return {methods,metrics,byFamily,bySetting,sensitivity,mutation,foldCounts:Array.from({length:5},(_,f)=>edges.filter(r=>r.fold===f).length),synthetic,predictions};
}
function plot(r){const W=920,H=495,m=r.methods,max=Math.max(...m.map(x=>r.metrics[x].mse));let b=`<rect width="${W}" height="${H}" fill="white"/><text x="24" y="34" font-size="23" font-weight="bold">TaskWeb: partial-graph calibration, blocked pair evaluation</text><text x="24" y="60" font-size="15">3,087 held-out setting-pair summaries; lower MSE is better</text>`;m.forEach((s,i)=>{let y=89+i*49,v=r.metrics[s].mse;b+=`<text x="24" y="${y+20}" font-size="16">${s.replaceAll("_"," ")}</text><rect x="235" y="${y}" width="${570*v/max}" height="29" fill="${s==="two_hop"?"#D55E00":s==="common_driver"?"#0072B2":"#8799aa"}"/><text x="${245+570*v/max}" y="${y+20}" font-size="15">${v.toFixed(5)}</text>`});b+=`<text x="24" y="423" font-size="14">Both directions blocked together; separate graph, regression and test folds.</text><text x="24" y="450" font-size="14">In-setting calibration allowed; no zero-shot family transfer or temporal inference.</text>`;return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial,sans-serif">${b}</svg>\n`}
function csv(r){return ["setting,family,fold,target,source,pm,"+r.methods.join(","),...r.predictions.map(x=>[x.setting,x.family,x.fold,x.target,x.source,x.pm,...x.p].join(","))].join("\n")+"\n"}
module.exports={compute,plot,csv};
if(require.main===module){const fs=require('fs'),path=require('path');const r=compute(JSON.parse(fs.readFileSync(process.argv[2],'utf8')));const out=process.argv[3]||'.';fs.mkdirSync(out,{recursive:true});const {predictions,...summary}=r;fs.writeFileSync(path.join(out,'results.json'),JSON.stringify(summary,null,2)+'\n');fs.writeFileSync(path.join(out,'forecasts.csv'),csv(r));fs.writeFileSync(path.join(out,'results.svg'),plot(r));}
