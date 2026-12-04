// Node >=18. Run: node run.mjs input.json output-directory
import fs from "node:fs";
function run(input){
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length, dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), clip=x=>Math.max(0,Math.min(1,x)), models=["persistence","historical","null","additive","interaction"];
 function solve(a,b){a=a.map((r,i)=>[...r,b[i]]);const n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(a[j][i])>Math.abs(a[p][i]))p=j;[a[i],a[p]]=[a[p],a[i]];const d=a[i][i];if(Math.abs(d)<1e-14)throw Error("singular");for(let k=i;k<=n;k++)a[i][k]/=d;for(let j=0;j<n;j++)if(j!==i){const f=a[j][i];for(let k=i;k<=n;k++)a[j][k]-=f*a[i][k];}}return a.map(r=>r[n]);}
 function rows(data){return data.runs.flatMap(([id,recur,epochs])=>[0,1,2].map(t=>({id,recur,epoch:t+1,x:epochs[t].slice(0,8).map(x=>x/100),loss:epochs[t][8],y:epochs[t+1].slice(0,8).map(x=>x/100)})));}
 function features(r,j,m){const x=r.x[j], l=r.loss;let f=[x,x*x,r.epoch,l,l*l,r.recur,x*l];if(m!=="null"){f.push(...r.x.filter((_,i)=>i!==j));if(m==="interaction")for(let i=0;i<8;i++)for(let k=i+1;k<8;k++)f.push(r.x[i]*r.x[k]);}return f;}
 function fit(train,j,m){if(m==="persistence")return r=>r.x[j];const y=train.map(r=>r.y[j]-r.x[j]), ym=mean(y);if(m==="historical")return r=>clip(r.x[j]+ym);const f=train.map(r=>features(r,j,m)), fm=f[0].map((_,i)=>mean(f.map(r=>r[i]))), sd=fm.map((v,i)=>Math.sqrt(mean(f.map(r=>(r[i]-v)**2)))||1), scale=r=>r.map((v,i)=>(v-fm[i])/sd[i]), X=f.map(scale), n=X.length, a=solve(X.map((r,i)=>X.map((s,k)=>dot(r,s)+(i===k?.1*n:0))),y.map(v=>v-ym));return r=>clip(r.x[j]+ym+dot(a,X.map(s=>dot(s,scale(features(r,j,m))))));}
 function forecast(data){const all=rows(data),out=[];for(const [id] of data.runs){const train=all.filter(r=>r.id!==id&&r.epoch<=2),test=all.find(r=>r.id===id&&r.epoch===3);for(let j=0;j<8;j++){const row={id,task:data.tasks[j],origin:test.x[j],actual:test.y[j],event:Math.round(1000*(test.y[j]-test.x[j]))>=20,predictions:{}};for(const m of models){const pred=fit(train,j,m)(test),res=[];for(const [other] of data.runs)if(other!==id){const fn=fit(train.filter(r=>r.id!==other),j,m);for(const r of train.filter(r=>r.id===other))res.push(r.y[j]-fn(r));}const p=(1+res.filter(e=>clip(pred+e)-test.x[j]>=.02-1e-12).length)/(2+res.length);row.predictions[m]={pred,p};}out.push(row);}}return out;}
 const forecasts=forecast(input);const mutated={...input,runs:input.runs.map(([id,r,e])=>[id,r,e.map((row,t)=>t===3?row.map((v,j)=>j<8?100-v:v):row)])};const changed=forecast(mutated);if(!forecasts.every((r,i)=>JSON.stringify(r.predictions)===JSON.stringify(changed[i].predictions)))throw Error("leakage");
 const loss=(r,m,type)=>{const {pred,p}=r.predictions[m];return type==="mse"?(pred-r.actual)**2:type==="brier"?(p-Number(r.event))**2:-(r.event?Math.log(p):Math.log(1-p));};
 const metrics=Object.fromEntries(models.map(m=>[m,Object.fromEntries(["mse","brier","logloss"].map(t=>[t,mean(forecasts.map(r=>loss(r,m,t)))]))]));
 const perRun=input.runs.map(([id])=>({id,metrics:Object.fromEntries(models.map(m=>[m,Object.fromEntries(["mse","brier","logloss"].map(t=>[t,mean(forecasts.filter(r=>r.id===id).map(r=>loss(r,m,t)))]))]))}));
 let seed=20261204;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
 const comparisons={};for(const m of models.filter(m=>m!=="interaction"))for(const t of ["mse","logloss"]){const d=perRun.map(r=>r.metrics[m][t]-r.metrics.interaction[t]), bs=Array.from({length:10000},()=>mean(d.map(()=>d[Math.floor(rand()*d.length)]))).sort((a,b)=>a-b);comparisons[m+"-"+t]={mean:mean(d),interval:[bs[250],bs[9749]],perRun:d,leaveOneOut:d.map((_,i)=>mean(d.filter((_,j)=>i!==j)))};}
 const kc=Math.cbrt(.48), mass=k=>1+k**3*(1/.8**2+1/.8), stat=k=>-.6+k**3/.8, root=k=>{let lo=-.6,hi=2;for(let i=0;i<100;i++){let s=(lo+hi)/2;if((s+.6)*(s+.8)*(s+1)>k**3)hi=s;else lo=s;}return(lo+hi)/2;};
 const sweep=[];for(let j=1;j<=6;j++)for(const sign of [-1,1]){const delta=sign*10**(-j),k=kc+delta,exact=root(k),s=stat(k),corrected=s/mass(k);sweep.push({delta,k,exact,static:s,corrected,staticError:Math.abs(exact-s),correctedError:Math.abs(exact-corrected)});}
 const a=kc/.8,b=-(4/3)*a**3/.8,c=kc*a,d=kc*b-(4/3)*c**3,cubic=kc*d-4/3, slope=3*kc**2/.8;
 const math={kc,mass:mass(kc),staticSlope:slope,correctedSlope:slope/mass(kc),staticCubic:cubic,correctedCubic:cubic/mass(kc),amplitudeSquaredRatio:-slope/cubic,sweep};
 const summary={runs:input.runs.length,forecasts:forecasts.length,events:forecasts.filter(r=>r.event).length,changed:forecasts.filter((r,i)=>r.actual!==changed[i].actual).length,metrics,perRun,comparisons,math};
 return {summary,forecasts};
}
function plot(summary){
 const W=760,H=360,m=48, colors=["#0072b2","#009e73","#999999","#e69f00","#d55e00"],esc=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;");
 let p=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#202020" font-size="11"><text x="20" y="22" font-size="15" font-weight="bold">Mass-corrected reduction and exploratory HRM transfer</text><text x="40" y="45" font-weight="bold">A. Eigenvalue approximation error</text><text x="410" y="45" font-weight="bold">B. Held-out epoch-4 MSE</text>`;
 const X=d=>m+(-Math.log10(Math.abs(d))-1)*52,Y=e=>280-(Math.log10(e)+14)*15.5;
 for(let j=1;j<=6;j++)p+=`<text x="${X(10**-j)}" y="299" text-anchor="middle">1e-${j}</text>`;
 for(let j=-14;j<=0;j+=2)p+=`<path d="M48 ${Y(10**j)}H308" stroke="#ddd"/><text x="43" y="${Y(10**j)+4}" text-anchor="end">1e${j}</text>`;
 for(const [key,col] of [["staticError",colors[4]],["correctedError",colors[0]]])for(const sign of [-1,1]){const arr=summary.math.sweep.filter(r=>Math.sign(r.delta)===sign);p+=`<polyline points="${arr.map(r=>`${X(r.delta)},${Y(r[key])}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2" ${sign<0?'stroke-dasharray="4 3"':""}/>`;}
 p+=`<text x="50" y="320" fill="${colors[4]}">Static Schur</text><text x="150" y="320" fill="${colors[0]}">Mass corrected</text><text x="50" y="338">Dashed: below threshold; solid: above</text>`;
 const entries=Object.entries(summary.metrics), max=Math.max(...entries.map(([_,v])=>v.mse));
 entries.forEach(([k,v],i)=>{const y=65+i*44;p+=`<text x="410" y="${y}">${esc(k)}</text><rect x="410" y="${y+6}" width="${v.mse/max*275}" height="16" fill="${colors[i]}"/><text x="${415+v.mse/max*275}" y="${y+19}">${(1000*v.mse).toFixed(2)}</text>`;});
 return p+`<text x="410" y="310">MSE × 1000; 7 architecture runs, seed 0</text><text x="410" y="328">Exploratory; no replicated seeds</text></g></svg>`;
}
const result=run(JSON.parse(fs.readFileSync(process.argv[2],"utf8")));fs.mkdirSync(process.argv[3],{recursive:true});fs.writeFileSync(process.argv[3]+"/results.json",JSON.stringify(result,null,2)+"\n");fs.writeFileSync(process.argv[3]+"/results.svg",plot(result.summary)+"\n");
