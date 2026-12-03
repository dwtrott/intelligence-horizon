import {readFileSync, writeFileSync} from "node:fs";
function run(csvs) {
 const source=new Set(), rows=[];
 for(const csv of csvs){const lines=csv.trim().split(/\r?\n/);for(const line of lines.slice(1)){const [sha,path,blob,model,step,shots,ppl,y,a,p,s]=line.split(",");if(+shots!==0||!blob||!path)throw Error("bad provenance");source.add(sha);const size=Number(model.slice(7,-1))*(model.endsWith("m")?1e6:1e9);const r={model,size,step:+step,loss:Math.log(+ppl),origin_target:+y,arc_easy:+a,piqa:+p,sciq:+s};if(!Object.values(r).slice(1).every(Number.isFinite))throw Error("nonfinite source");rows.push(r)}}
 if(source.size!==1)throw Error("mixed source");
 const indexed=new Map(rows.map(r=>[r.model+":"+r.step,r]));if(indexed.size!==rows.length)throw Error("duplicate");
 const panel=rows.flatMap(r=>{const t=indexed.get(r.model+":"+(r.step+10000));return t?[{...r,target_step:t.step,y:t.origin_target,log_compute:Math.log(6*r.size*t.step*2097152)}]:[]});
 const groups=[...new Set(panel.map(r=>r.size))].sort((a,b)=>a-b);
 const features={A:["loss"],B:["loss","log_compute"],C:["loss","log_compute","arc_easy","piqa","sciq"],D:["loss","log_compute","origin_target"],E:["loss","log_compute","origin_target","arc_easy","piqa","sciq"]};
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length, sigmoid=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
 const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
 function solve(H,g){const a=H.map((r,i)=>[...r,g[i]]), n=g.length;for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(a[j][i])>Math.abs(a[k][i]))k=j;[a[i],a[k]]=[a[k],a[i]];const d=a[i][i];if(Math.abs(d)<1e-15)throw Error("singular");for(let j=i;j<=n;j++)a[i][j]/=d;for(let j=0;j<n;j++)if(j!==i){const f=a[j][i];for(let k=i;k<=n;k++)a[j][k]-=f*a[i][k];}}return a.map(r=>r[n]);}
 function fit(train,test,names){const mu=names.map(k=>mean(train.map(r=>r[k]))), sd=names.map((k,i)=>Math.sqrt(mean(train.map(r=>(r[k]-mu[i])**2)))||1);const vec=r=>[1,...names.map((k,i)=>(r[k]-mu[i])/sd[i])], x=train.map(vec), n=names.length+1, y=train.map(r=>r.y), counts={};for(const r of train)counts[r.model]=(counts[r.model]||0)+1;const w=train.map(r=>1/counts[r.model]/Object.keys(counts).length);
 let b=Array(n).fill(0);
 const obj=b=>x.reduce((s,v,i)=>{const t=dot(v,b);return s+w[i]*(Math.max(t,0)+Math.log1p(Math.exp(-Math.abs(t)))-y[i]*t)},0)+.005*dot(b.slice(1),b.slice(1));
 for(let it=0;it<100;it++){let g=Array(n).fill(0),H=Array.from({length:n},()=>Array(n).fill(0));for(let i=0;i<x.length;i++){let p=sigmoid(dot(x[i],b));for(let j=0;j<n;j++){g[j]+=w[i]*(p-y[i])*x[i][j];for(let k=0;k<n;k++)H[j][k]+=w[i]*p*(1-p)*x[i][j]*x[i][k]}}for(let j=1;j<n;j++){g[j]+=.01*b[j];H[j][j]+=.01;}if(Math.sqrt(dot(g,g))<1e-9)return test.map(r=>sigmoid(dot(vec(r),b)));const d=solve(H,g), old=obj(b);let alpha=1, next;do{next=b.map((v,j)=>v-alpha*d[j]);if(obj(next)<=old+1e-14)break;alpha/=2;}while(alpha>1e-9);b=next;}
 throw Error("Newton did not converge");}
 const preds=[];
 for(const held of groups){const train=panel.filter(r=>r.size!==held&&r.target_step<=70000),test=panel.filter(r=>r.size===held&&r.step>=70000);if(train.length<20||!test.length||Math.max(...train.map(r=>r.target_step))>Math.min(...test.map(r=>r.step)))throw Error("bad split");let p={};for(const [k,names] of Object.entries(features))p[k]=fit(train,test,names);for(let i=0;i<test.length;i++)preds.push({...test[i],training_rows:train.length,...Object.fromEntries(Object.entries(p).map(([k,v])=>[k,v[i]])),persistence:test[i].origin_target});}
 const keys=[...Object.keys(features),"persistence"],clamp=p=>Math.min(1-1e-8,Math.max(1e-8,p)), logloss=(y,p)=>-y*Math.log(clamp(p))-(1-y)*Math.log1p(-clamp(p)), brier=(y,p)=>y*(1-p)**2+(1-y)*p*p;
 const bySize=groups.map(size=>{const a=preds.filter(r=>r.size===size),out={size,n:a.length};for(const k of keys){out[k+"_logloss"]=mean(a.map(r=>logloss(r.y,r[k])));out[k+"_brier"]=mean(a.map(r=>brier(r.y,r[k])))}return out});
 const scores={};for(const k of keys)for(const m of ["logloss","brier"])scores[k+"_"+m]=mean(bySize.map(r=>r[k+"_"+m]));
 const comparisons={};for(const [a,b] of [["B","C"],["D","E"],["persistence","C"]]){const d=bySize.map(r=>r[a+"_logloss"]-r[b+"_logloss"]),boot=[];function recur(depth,total){if(depth===d.length){boot.push(total/d.length);return;}for(const x of d)recur(depth+1,total+x)}recur(0,0);boot.sort((a,b)=>a-b);comparisons[a+" minus "+b]={mean:mean(d),size_bootstrap_95:[boot[Math.floor(.025*(boot.length-1))],boot[Math.ceil(.975*(boot.length-1))]],by_size:Object.fromEntries(groups.map((g,i)=>[g,d[i]]))}}
 const calibration={};for(const k of keys){calibration[k]=[];for(let i=0;i<10;i++){const a=preds.filter(r=>Math.min(9,Math.floor(r[k]*10))===i);if(a.length)calibration[k].push({bin:[i/10,(i+1)/10],n:a.length,predicted:mean(a.map(r=>r[k])),observed:mean(a.map(r=>r.y))});}}
 return {source_sha:[...source][0],source_rows:rows.length,eligible_rows:panel.length,test_rows:preds.length,size_groups:groups.length,horizon:10000,cutoff:70000,loss_kind:"natural log of LAMBADA final-word perplexity (task-specific proxy)",scores,comparisons,bySize,calibration,warning:"Exploratory proxy benchmark pilot; exact empirical size bootstrap is descriptive, not independent-family inference. No general loss or frontier inference.",predictions:preds};
}
const sizes=["70m","410m","1.4b","6.9b","12b"];
const result=run(sizes.map(s=>readFileSync("data/pythia_"+s+"_proxy.csv","utf8")));
writeFileSync(process.argv[2]||"archived_pilot.json",JSON.stringify(result,null,2)+"\n");
console.log(JSON.stringify({...result,predictions:undefined},null,2));
