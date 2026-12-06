// Deterministic numerical experiment; Node.js, no dependencies.
function run(input){
 const a=.8,h=.08,N=1024, ns=[8,16,32],etas=[1e-5,1e-4,1e-3],gains=Array.from({length:49},(_,i)=>i/4);
 let seed=61206;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
 const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0),norm=x=>Math.sqrt(dot(x,x)),mv=(A,x)=>A.map(v=>dot(v,x));
 const ortho=n=>{const u=Array.from({length:n},()=>2*rng()-1),v=Array.from({length:n},()=>2*rng()-1),b=u.map(x=>x/norm(u)),d=dot(b,v),w=v.map((x,i)=>x-d*b[i]);return [b,w.map(x=>x/norm(w))]};
 const mods=input.weights.map(({seed,W})=>{let f=Math.sqrt(W.flat().reduce((s,v)=>s+v*v,0)),A=W.map(r=>r.map(v=>v*a/f)),B=ortho(W.length),C=ortho(W.length);const moments=Array.from({length:100},()=>[0,0,0,0]);for(let j=0;j<2;j++){let x=B[j];for(let t=0;t<100;t++){for(let i=0;i<2;i++)moments[t][2*i+j]=dot(C[i],x);x=mv(A,x)}}return {seed,A,B,C,moments}});
 const cm=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]], add=(a,b)=>[a[0]+b[0],a[1]+b[1]],sub=(a,b)=>[a[0]-b[0],a[1]-b[1]],abs=x=>Math.hypot(...x);
 const prod=(A,B)=>[add(cm(A[0],B[0]),cm(A[1],B[2])),add(cm(A[0],B[1]),cm(A[1],B[3])),add(cm(A[2],B[0]),cm(A[3],B[2])),add(cm(A[2],B[1]),cm(A[3],B[3]))];
 const fn=A=>Math.hypot(...A.flat());
 const trig=Array.from({length:N},(_,i)=>Array.from({length:100},(_,j)=>[Math.cos(2*Math.PI*i*(j+1)/N),Math.sin(2*Math.PI*i*(j+1)/N)]));
 function transfer(m){return trig.map(row=>{let r=[[0,0],[0,0],[0,0],[0,0]];for(let j=0;j<m.length;j++)for(let k=0;k<4;k++){r[k][0]+=m[j][k]*row[j][0];r[k][1]+=m[j][k]*row[j][1]}return r})}
 function channel(m,E){let G=transfer(m),L=m.reduce((s,v,j)=>s+(j+1)*norm(v),0),M=Math.max(...G.map(fn))+Math.PI/N*L;return {G,L,M,E}}
 function evalPair(A,B){let loops=A.G.map((g,i)=>prod(g,B.G[i])), err=A.E*B.M+B.E*A.M+A.E*B.E, lip=A.L*B.M+B.L*A.M;return gains.map(k=>{let k2=k*k,min=Infinity,phase=0,last=null,first=null;for(const L of loops){let F=L.map((v,j)=>[(j===0||j===3?1:0)-k2*v[0],-k2*v[1]]),d=sub(cm(F[0],F[3]),cm(F[1],F[2])),s=fn(F),q=abs(d)/Math.max(s,1e-300);min=Math.min(min,q);let p=Math.atan2(d[1],d[0]);if(first===null)first=p;if(last!==null)phase+=Math.atan2(Math.sin(p-last),Math.cos(p-last));last=p}phase+=Math.atan2(Math.sin(first-last),Math.cos(first-last));return {count:Math.round(phase/(2*Math.PI)),cert:min>k2*(err+2*Math.PI/N*lip)+1e-10}})}
 const pairs=[];for(let i=0;i<mods.length;i++)for(let j=i+1;j<mods.length;j++)pairs.push([i,j]);
 const ref=mods.map(m=>channel(m.moments,a**100/(1-a)));const truth=pairs.map(([i,j])=>evalPair(ref[i],ref[j]));
 const refKnown=truth.flat().filter(t=>t.cert).length,refUnstable=truth.flat().filter(t=>t.cert&&t.count>0).length;
 const rows=[],forecastRows=[],responseRows=[],checks=[];
 function simulate(m,u){let x=m.A.map(()=>0);return u.map(v=>{x=mv(m.A,x).map((z,i)=>Math.tanh(z+m.B[0][i]*v[0]+m.B[1][i]*v[1]));return m.C.map(c=>dot(c,x))})}
 function pulse(m,eta){let M=Array.from({length:32},()=>[0,0,0,0]);for(let j=0;j<2;j++){const u=Array.from({length:32},(_,t)=>[t===0&&j===0?h:0,t===0&&j===1?h:0]),y=simulate(m,u);for(let t=0;t<32;t++)for(let i=0;i<2;i++)M[t][2*i+j]=y[t][i]/h+eta*(rng()-rng())/h}return M}
 function prediction(m,u,t,i,own){let s=0;for(let j=0;j<Math.min(m.length,t+1);j++)for(let l=0;l<2;l++)if(!own||l===i)s+=m[j][2*i+l]*u[t-j][l];return s}
 const test=mods.map(m=>Array.from({length:8},()=>{const u=Array.from({length:40},()=>Array.from({length:2},()=>rng()<.5?-.12:.12));return {u,y:simulate(m,u)}}));
 for(const eta of etas)for(let trial=0;trial<8;trial++){const measured=mods.map(m=>pulse(m,eta));for(const n of ns){
 const bounds=Array.from({length:n},(_,j)=>h*h/3*a**j*(1-a**(2*(j+1)))/(1-a*a)+eta/h);
 const E=2*bounds.reduce((s,v)=>s+v,0)+a**n/(1-a);
 for(let i=0;i<mods.length;i++)for(let t=0;t<n;t++)for(let l=0;l<4;l++)if(Math.abs(measured[i][t][l]-mods[i].moments[t][l])>bounds[t]+1e-12)throw Error("moment bound");
 const fits=measured.map(m=>channel(m.slice(0,n),E));
 for(let p=0;p<pairs.length;p++){let [i,j]=pairs[p],pred=evalPair(fits[i],fits[j]),known=0,wrong=0,cert=0,bad=0,falseStable=0,unresolvedCert=0;for(let k=0;k<gains.length;k++){let t=truth[p][k],v=pred[k];if(!t.cert){if(v.cert)unresolvedCert++;continue}known++;if(t.count!==v.count)wrong++;if(t.count>0&&v.count===0)falseStable++;if(v.cert){cert++;if(t.count!==v.count)bad++}}rows.push({eta,n,trial,pair:p,known,wrong,cert,bad,falseStable,unresolvedCert});forecastRows.push({eta,n,trial,pair:p,counts:pred.map(v=>v.count),cert:pred.map(v=>+v.cert)})}
 for(let i=0;i<mods.length;i++){let errs=[0,0,0,0],den=0;for(const {u,y} of test[i])for(let t=0;t<u.length;t++)for(let j=0;j<2;j++){const preds=[t?y[t-1][j]:0,0,prediction(measured[i].slice(0,n),u,t,j,true),prediction(measured[i].slice(0,n),u,t,j,false)];preds.forEach((v,k)=>errs[k]+=(v-y[t][j])**2);den++}responseRows.push({eta,n,trial,seed:mods[i].seed,mse:errs.map(v=>v/den)})}
 }}
 const agg=[];for(const eta of etas)for(const n of ns){let R=rows.filter(v=>v.eta===eta&&v.n===n),S=responseRows.filter(v=>v.eta===eta&&v.n===n);let sum=k=>R.reduce((s,v)=>s+v[k],0);agg.push({eta,n,known:sum('known'),wrong:sum('wrong'),cert:sum('cert'),bad:sum('bad'),falseStable:sum('falseStable'),unresolvedCert:sum('unresolvedCert'),mse:[0,1,2,3].map(k=>S.reduce((s,v)=>s+v.mse[k],0)/S.length),leaveOut:mods.map((m,i)=>{let r=R.filter(v=>!pairs[v.pair].includes(i));return {seed:m.seed,wrong:r.reduce((s,v)=>s+v.wrong,0),known:r.reduce((s,v)=>s+v.known,0)}})})}
 return {refKnown,refUnstable,totalReference:pairs.length*gains.length,gains,pairs:pairs.map(p=>p.map(i=>mods[i].seed)),truth,agg,rows,forecastRows,responseRows};
}
const fs=require('node:fs');const path=require('node:path');const input=JSON.parse(fs.readFileSync(process.argv[2]||path.join(__dirname,'../2026-12-06-flip-oscillatory/inputs.json'),'utf8'));const r=run(input);if(JSON.stringify(r)!==JSON.stringify(run(input)))throw Error('reproduction mismatch');fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(r)+'\n');console.log(JSON.stringify(r.agg,null,2));
