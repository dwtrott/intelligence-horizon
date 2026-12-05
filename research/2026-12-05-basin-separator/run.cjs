function run(data){
 const avg=x=>x.reduce((s,v)=>s+v,0)/x.length, dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0), clip=x=>Math.max(0,Math.min(1,x));
 const lambda=1.2,d=.2,h=.025,f=m=>Math.tanh(lambda*m+h);
 function bisect(lo,hi,g){if(!(g(lo)<=0&&g(hi)>=0))throw Error("bad bracket");for(let j=0;j<60;j++){const mid=(lo+hi)/2;if(g(mid)>0)hi=mid;else lo=mid}return (lo+hi)/2}
 const z=bisect(-.4,0,m=>f(m)-m), L=lambda*(1-z*z), r=d*(1-z*z), c=z*(1-z*z)*d*d/(L-r*r), c1=z*d*d/lambda;
 function step(m,q){const x=Math.tanh(lambda*m+h+d*q),y=Math.tanh(lambda*m+h-d*q);return [(x+y)/2,(x-y)/2]}
 function end(m,q){for(let j=0;j<300;j++)[m,q]=step(m,q);return m}
 const basin=[.01,.02,.05,.1,.2,.4,.8].map(q=>{const b=bisect(z-.05,z,m=>end(m,q)-z), one=bisect(z-.05,z,m=>step(m,q)[0]-z), [m2,q2]=step(z+c*q*q,q);return {q,b,one,width:z-b,oneWidth:z-one,ratio:(b-z)/(c*q*q),oneRatio:(b-z)/(c1*q*q),invarianceResidual:m2-z-c*q2*q2}});
 const names=[...new Set(data.rows.map(v=>v[0]))], tasks=[...new Set(data.rows.map(v=>v[1]))].sort(), family=n=>n.split("-")[0].replace(/[0-9]+$/,"")==="k"?"K2":n.startsWith("olmo")?"OLMo":n.startsWith("pythia")?"Pythia":n.startsWith("amber")?"Amber":n.startsWith("k2")?"K2":(()=>{throw Error(n)})();
 if(tasks.length!==6)throw Error("tasks");
 const windows=[];
 for(const n of names){let map=new Map(); for(const [name,task,ck,a] of data.rows.filter(v=>v[0]===n)){if(!map.has(ck))map.set(ck,{}); if(task in map.get(ck))throw Error("duplicate");map.get(ck)[task]=a}
  const key=k=>Number(k.match(/(?:step|ckpt_)(\d+)/)[1]), rows=[...map].sort((a,b)=>key(a[0])-key(b[0])).map(([ck,o])=>({ck,x:tasks.map(t=>o[t])}));if(rows.some(a=>a.x.some(v=>!Number.isFinite(v))))throw Error("incomplete");const N=rows.length,cut=Math.ceil(.6*(N-1));
  for(let i=1;i+4<N;i++){const fit=i+4<=cut, test=i>=cut&&(i-cut)%4===0;if(!fit&&!test)continue;windows.push({id:n+"/"+rows[i].ck,model:n,family:family(n),fit,test,t:i/(N-1),x:rows[i].x,v:rows[i].x.map((v,j)=>v-rows[i-1].x[j]),y:rows[i+4].x})}
 }
 function pca(rows){let mu=tasks.map((_,i)=>avg(rows.map(w=>w.x[i]))), A=mu.map((m,i)=>mu.map((n,j)=>avg(rows.map(w=>(w.x[i]-m)*(w.x[j]-n))))), U=mu.map((_,i)=>mu.map((_,j)=>+(i===j)));
  for(let it=0;it<200;it++){let p=0,q=1;for(let i=0;i<6;i++)for(let j=i+1;j<6;j++)if(Math.abs(A[i][j])>Math.abs(A[p][q]))[p,q]=[i,j]; if(Math.abs(A[p][q])<1e-14)break;let angle=.5*Math.atan2(2*A[p][q],A[q][q]-A[p][p]),c=Math.cos(angle),s=Math.sin(angle);let R=mu.map((_,i)=>mu.map((_,j)=>i===j?i===p||i===q?c:1:i===p&&j===q?s:i===q&&j===p?-s:0));const mm=(X,Y)=>X.map(x=>Y[0].map((_,j)=>dot(x,Y.map(y=>y[j]))));A=mm(mm(R[0].map((_,i)=>R.map(a=>a[i])),A),R);U=mm(U,R)}
  let order=mu.map((_,i)=>i).sort((i,j)=>A[j][j]-A[i][i]), basis=order.map(i=>U.map(a=>a[i])), values=order.map(i=>A[i][i]), total=values.reduce((a,b)=>a+b,0); if(basis.some((v,i)=>basis.some((u,j)=>Math.abs(dot(v,u)-+(i===j))>1e-10)))throw Error("PCA orthogonality");if(values.some(v=>v< -1e-10))throw Error("PCA negative");return {mu,basis,values,fractions:values.map(v=>v/total)};
 }
 function solve(A,b){A=A.map((a,i)=>[...a,b[i]]);let N=b.length;for(let i=0;i<N;i++){let pivot=i;for(let j=i+1;j<N;j++)if(Math.abs(A[j][i])>Math.abs(A[pivot][i]))pivot=j;[A[i],A[pivot]]=[A[pivot],A[i]];let v=A[i][i];if(Math.abs(v)<1e-12)throw Error("singular");for(let k=i;k<=N;k++)A[i][k]/=v;for(let j=0;j<N;j++)if(j!==i){v=A[j][i];for(let k=i;k<=N;k++)A[j][k]-=v*A[i][k]}}return A.map(a=>a[N])}
 function ridge(X,y){const mu=X[0].map((_,i)=>avg(X.map(x=>x[i]))),sd=mu.map((m,i)=>Math.sqrt(avg(X.map(x=>(x[i]-m)**2)))||1),Z=X.map(x=>x.map((v,i)=>(v-mu[i])/sd[i])),ym=avg(y),A=mu.map((_,i)=>mu.map((_,j)=>avg(Z.map(z=>z[i]*z[j]))+.1*+(i===j))),b=mu.map((_,i)=>avg(Z.map((z,j)=>z[i]*(y[j]-ym)))),beta=solve(A,b);return x=>ym+dot(beta,x.map((v,i)=>(v-mu[i])/sd[i]))}
 const methods=["persistence","historical","common","additive","nonlinear","rank1","rank2","rank3"];
 function features(w,j,method,P){const x=w.x[j],t=w.t,v=w.v[j],base=[x,x*x,t,t*t,x*t,v];if(method==="common")return base;
 const pair=V=>V.flatMap((a,i)=>V.slice(i).map(b=>a*b));
 if(method==="additive")return [...base,...w.x.filter((_,i)=>i!==j),...w.v.filter((_,i)=>i!==j)];
 if(method==="nonlinear")return [...base,...w.x.filter((_,i)=>i!==j),...w.v.filter((_,i)=>i!==j),...pair(w.v)];
 const k=+method.slice(4),B=P.basis.slice(0,k),level=B.map(b=>dot(b,w.x.map((v,i)=>v-P.mu[i]))),change=B.map(b=>dot(b,w.v));return [...base,...level,...change,...pair(change)]}
 const forecasts=[], PCAs=[], families=[...new Set(windows.map(w=>w.family))];
 for(const fam of families){const train=windows.filter(w=>w.fit&&w.family!==fam), test=windows.filter(w=>w.test&&w.family===fam),P=pca(train);PCAs.push({family:fam,train:train.length,test:test.length,...P});for(let j=0;j<6;j++){const y=train.map(w=>w.y[j]-w.x[j]);for(const method of methods){const pred=method==="persistence"?()=>0:method==="historical"?()=>avg(y):ridge(train.map(w=>features(w,j,method,P)),y);
 const point=w=>clip(w.x[j]+(method==="persistence"||method==="historical"?pred():pred(features(w,j,method,P)))),res=train.map(w=>w.y[j]-point(w));
 function forecast(w){const p=point(w),pr=(1+res.filter(e=>Math.abs(clip(p+e)-w.x[j])>=.02-1e-12).length)/(res.length+2);return {p,pr}}
 for(const w of test){const a=forecast(w),changed={...w,y:w.y.map(v=>1-v)},b=forecast(changed);if(a.p!==b.p||a.pr!==b.pr)throw Error("destination mutation");forecasts.push({id:w.id,family:fam,task:tasks[j],method,origin:w.x[j],actual:w.y[j],event:+(Math.abs(w.y[j]-w.x[j])>=.02-1e-12),...a})}
 }}}
 function scores(a){return {n:a.length,mse:avg(a.map(w=>(w.p-w.actual)**2)),log:avg(a.map(w=>-Math.log(w.event?w.pr:1-w.pr))),brier:avg(a.map(w=>(w.pr-w.event)**2))}}
 const metrics=Object.fromEntries(methods.map(m=>[m,scores(forecasts.filter(w=>w.method===m))])), byFamily=Object.fromEntries(families.map(f=>[f,Object.fromEntries(methods.map(m=>[m,scores(forecasts.filter(w=>w.family===f&&w.method===m))]))]));
 const sensitivity=Object.fromEntries(methods.filter(m=>m!=="persistence").map(m=>[m,Object.fromEntries(["persistence","common","nonlinear"].filter(b=>m!==b).map(b=>[b,Object.fromEntries(["mse","log","brier"].map(k=>{const ds=families.map(f=>scores(forecasts.filter(w=>w.method===b&&w.family!==f))[k]-scores(forecasts.filter(w=>w.method===m&&w.family!==f))[k]);return [k,{delta:metrics[b][k]-metrics[m][k],range:[Math.min(...ds),Math.max(...ds)]}]}))]))]));
 return {source:data.blob,lambda,d,h,z,L,r,c,c1,basin,PCAs,metrics,byFamily,sensitivity,events:forecasts.filter(w=>w.method==="persistence"&&w.event).length,forecasts};
}
function plot(R){
 const names=Object.keys(R.metrics),esc=s=>s.replace(/&/g,"&amp;"),txt=(x,y,s,sz=14,anchor="start")=>`<text x="${x}" y="${y}" font-size="${sz}" text-anchor="${anchor}" fill="#15202b">${esc(s)}</text>`,line=(x1,y1,x2,y2)=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#cbd5e1"/>`;
 let out=`<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="690" viewBox="0 0 1050 690" font-family="sans-serif"><rect width="1050" height="690" fill="white"/>`+txt(30,34,"Basin separator and held-out observable reduction — 2026-12-05",23)+txt(30,65,"A. Synthetic basin boundary: quadratic coefficient",17)+txt(555,65,"B. Four-checkpoint point MSE (×1000)",17);
 const xx=q=>80+(Math.log10(q)+2)/2*410, yy=v=>320-(v-.95)/.15*225;for(const v of [.95,1,1.05,1.1])out+=line(80,yy(v),490,yy(v))+txt(70,yy(v)+5,v.toFixed(2),12,"end");for(const q of [.01,.1,1])out+=line(xx(q),95,xx(q),320)+txt(xx(q),340,String(q),12,"middle");out+=`<polyline fill="none" stroke="#0072b2" stroke-width="3" points="${R.basin.map(v=>xx(v.q)+","+yy(v.ratio)).join(" ")}"/>`+R.basin.map(v=>`<circle cx="${xx(v.q)}" cy="${yy(v.ratio)}" r="4" fill="#0072b2"/>`).join("")+txt(285,365,"Initial transverse amplitude q (log scale)",13,"middle")+txt(80,385,"Ratio: numerical width / stable-manifold prediction",12);
 const bars=(key,x0,y0,width,height)=>{const max=Math.max(...names.map(m=>R.metrics[m][key]))*1.1;return names.map((m,i)=>{let v=R.metrics[m][key],y=y0+i*height/8;return txt(x0,y+13,m,12)+`<rect x="${x0+95}" y="${y}" width="${width*v/max}" height="16" fill="${m.startsWith("rank")?"#0072b2":"#8b98a5"}"/>`+txt(x0+100+width*v/max,y+13,(v*(key==="mse"?1000:1)).toFixed(4),11)}).join("")};
 out+=bars("mse",555,85,315,250)+txt(30,422,"C. Event log loss (lower is better)",17)+bars("log",30,440,315,200)+txt(555,422,"D. Training-only PCA cumulative explained variance",17);
 for(let i=0;i<R.PCAs.length;i++){const p=R.PCAs[i],y=440+i*43;out+=txt(555,y+13,p.family,13);let cum=0;for(let j=0;j<6;j++){let v=p.fractions[j];out+=`<rect x="${640+cum*345}" y="${y}" width="${Math.max(0,v*345)}" height="18" fill="${["#0072b2","#56b4e9","#009e73","#e69f00","#999999","#cccccc"][j]}"/>`;cum+=v}out+=txt(640,y+33,"rank 1: "+(100*p.fractions[0]).toFixed(1)+"%   rank 3: "+(100*p.fractions.slice(0,3).reduce((s,v)=>s+v,0)).toFixed(1)+"%",11)}
 return out+txt(30,674,"Previously inspected Fluid panel; four family holdouts. PCA concerns benchmark observables, not architecture.",13)+"</svg>\n";
}
module.exports={run,plot};
if(require.main===module){const fs=require('fs'),path=require('path');const input=JSON.parse(fs.readFileSync(path.join(__dirname,'../2026-12-04-fluid-pretraining/input.json'),'utf8'));const r=run(input);fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(r,null,2)+'\n');fs.writeFileSync(path.join(__dirname,'results.svg'),plot(r));}
