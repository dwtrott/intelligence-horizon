function study(raw, mutate=false){
const step=1250, origins=[12500,17500,22500], threshold=.002, n=11;
const family=c=>c==="c4"?"C4":c.startsWith("falcon")?"Falcon":c.includes("fineweb")?"FineWeb":"Dolma-DCLM";
const groups=["C4","Falcon","FineWeb","Dolma-DCLM"],pairs=new Map();
for(const line of raw.trim().split(/\r?\n/).slice(1)){
 const a=line.split(","),m=a[0].match(/^(.*)-(60M|90M|150M|300M)-5xC-(14|15)$/);if(!m)continue;
 const t=+a[1],v=a.slice(2).map(Number);if(t%step||t>23750||v.length!==n||a.slice(2).some(x=>!x.trim())||v.some(x=>!Number.isFinite(x)||x<1))continue;
 const id=m[1]+"|"+m[2],p=pairs.get(id)||{id,corpus:m[1],family:family(m[1]),size:parseInt(m[2]),runs:{14:new Map(),15:new Map()}};pairs.set(id,p);
 if(p.runs[m[3]].has(t))throw Error("duplicate "+id+" "+t);
 p.runs[m[3]].set(t,v);
}
let changed=0;
if(mutate)for(const p of pairs.values())if(p.family==="Dolma-DCLM"&&p.runs[14].has(23750)){p.runs[14].set(23750,p.runs[14].get(23750).map(v=>2*v));changed++}
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length, rows=[];
for(const p of pairs.values()){
 const states=new Map();for(const [t,v] of p.runs[14]){const w=p.runs[15].get(t);if(!w)continue;const a=v.map(v=>1/(1+Math.log(v))),b=w.map(v=>1/(1+Math.log(v)));states.set(t,{d:a.map((v,i)=>(v-b[i])/2),m:a.map((v,i)=>(v+b[i])/2)})}
 const first=Math.min(...states.keys()),f=states.get(first);
 for(let t=3750;t<=22500;t+=step){const c=states.get(t),q=states.get(t-step),s=states.get(t+step);if(!c||!q||!s||!f||first>=t)continue;
 rows.push({id:p.id,corpus:p.corpus,family:p.family,size:p.size,t,d:c.d,m:c.m,dd:c.d.map((v,i)=>v-q.d[i]),dm:c.m.map((v,i)=>v-q.m[i]),hist:c.d.map((v,i)=>(v-f.d[i])*step/(t-first)),y:s.d.map((v,i)=>v-c.d[i])})}
}
function feat(r,i,k){
 const d=r.d[i],v=r.dd[i],m=r.m[i],dm=r.dm[i],t=Math.log(r.t/1250),s=Math.log(r.size/60),drivers=[1,m,dm,t,s,m*m,dm*dm,t*t,s*s,m*t,m*s],o=r.d.filter((_,j)=>i!==j),l=r.dd.filter((_,j)=>i!==j),a=mean(o),b=mean(l);
 const f=[...drivers.map(z=>z*d),...drivers.map(z=>z*v),d**3,v**3];
 const extra=q=>[q,q*m,q*dm,q*t,q*s,q**3];
 if(k==="proxy")f.push(a,b);
 if(k==="compact")f.push(...extra(a),...extra(b));
 if(k==="full")for(const q of [...o,...l])f.push(...extra(q));
 return f;
}
function fit(X,y){
 const n=X.length,m=X[0].length,scale=Array.from({length:m},(_,j)=>Math.sqrt(mean(X.map(x=>x[j]**2)))||1),A=Array.from({length:m},()=>new Float64Array(m+1));
 for(let k=0;k<n;k++){const x=X[k].map((v,j)=>v/scale[j]);for(let j=0;j<m;j++){A[j][m]+=x[j]*y[k];for(let l=0;l<=j;l++)A[j][l]+=x[j]*x[l]}}
 for(let j=0;j<m;j++){for(let l=0;l<j;l++)A[l][j]=A[j][l];A[j][j]+=10}
 for(let j=0;j<m;j++){const p=A[j][j];if(!(p>0))throw Error("pivot");for(let l=j;l<=m;l++)A[j][l]/=p;for(let k=0;k<m;k++)if(k!==j){const q=A[k][j];for(let l=j;l<=m;l++)A[k][l]-=q*A[j][l]}}
 const b=A.map((r,j)=>r[m]/scale[j]);return x=>x.reduce((s,v,j)=>s+v*b[j],0)
}
const methods=["persistence","history","pooled","common","proxy","compact","full"],out=[],splits=[];
const clip=(v,d)=>Math.max(-.5,Math.min(.5,d+v))-d;
for(const t of origins)for(const f of groups){
 const tr=rows.filter(r=>r.family!==f&&r.t+step<=t-2*step),cal=rows.filter(r=>r.family!==f&&r.t+step>t-2*step&&r.t+step<=t),te=rows.filter(r=>r.family===f&&r.t===t);
 if(!tr.length||!cal.length||!te.length)throw Error("empty split");
 splits.push({origin:t,family:f,train:tr.length,cal:cal.length,test:te.length});
 for(let i=0;i<n;i++){
  const y=tr.map(r=>r.y[i]),avg=mean(y),models={persistence:r=>0,history:r=>r.hist[i],pooled:r=>avg};
  for(const k of ["common","proxy","compact","full"]){const model=fit(tr.map(r=>feat(r,i,k)),y);models[k]=r=>model(feat(r,i,k))}
  const residuals=Object.fromEntries(methods.map(k=>[k,cal.map(r=>r.y[i]-clip(models[k](r),r.d[i]))]));
  const prevalence=(1+cal.filter(r=>Math.abs(r.y[i])>=threshold).length)/(cal.length+2);
  for(const r of te){const predictions={},prob={prevalence};for(const k of methods){const p=clip(models[k](r),r.d[i]);predictions[k]=p;prob[k]=(1+residuals[k].filter(e=>Math.abs(clip(p+e,r.d[i]))>=threshold).length)/(cal.length+2)}out.push({id:r.id,corpus:r.corpus,family:f,size:r.size,t,domain:i,y:r.y[i],predictions,prob})}
 }
}
function score(data){return Object.fromEntries([...methods,"prevalence"].map(k=>{let mse=0,brier=0,logloss=0;for(const r of data){const e=+(Math.abs(r.y)>=threshold),p=r.prob[k];if(k!=="prevalence")mse+=(r.y-r.predictions[k])**2;brier+=(p-e)**2;logloss-=e*Math.log(p)+(1-e)*Math.log(1-p)}return [k,{mse:k==="prevalence"?null:mse/data.length,brier:brier/data.length,logloss:logloss/data.length}]}))}
const families=Object.fromEntries(groups.map(g=>{const q=out.filter(r=>r.family===g);return [g,{n:q.length,events:q.filter(r=>Math.abs(r.y)>=threshold).length,score:score(q)}]}));
const corp=[...new Set(out.map(r=>r.corpus))].sort(), perCorpus=Object.fromEntries(corp.map(c=>[c,score(out.filter(r=>r.corpus===c))]));
const equalFamily=Object.fromEntries([...methods,"prevalence"].map(k=>[k,Object.fromEntries(["mse","brier","logloss"].map(m=>[m,m==="mse"&&k==="prevalence"?null:mean(groups.map(g=>families[g].score[k][m]))]))]));
const exclude=Object.fromEntries(groups.map(g=>[g,score(out.filter(r=>r.family!==g))]));
return {summary:{pairs:pairs.size,targets:out.length,events:out.filter(r=>Math.abs(r.y)>=threshold).length,changed,splits,groupMembers:Object.fromEntries(groups.map(g=>[g,corp.filter(c=>family(c)===g)])),featureCounts:Object.fromEntries(["common","proxy","compact","full"].map(k=>[k,feat(rows[0],0,k).length])),pooled:score(out),equalFamily,families,exclude,perCorpus,origins:Object.fromEntries(origins.map(t=>[t,score(out.filter(r=>r.t===t))]))},out}
}
module.exports=study;
if(require.main===module){const fs=require("node:fs");fs.writeFileSync(process.argv[3]||"results.json",JSON.stringify(study(fs.readFileSync(process.argv[2],"utf8"),process.argv.includes("--mutate")),null,2))}
