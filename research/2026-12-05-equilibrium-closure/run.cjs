function run(D){
 const avg=a=>a.reduce((s,v)=>s+v,0)/a.length,clip=x=>Math.max(0,Math.min(100,x)),range=n=>Array.from({length:n},(_,i)=>i),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 function solve(A,b){A=A.map((r,i)=>[...r,b[i]]);let n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let v=A[i][i];if(Math.abs(v)<1e-14)throw Error("singular");for(let k=i;k<=n;k++)A[i][k]/=v;for(let j=0;j<n;j++)if(j!==i){v=A[j][i];for(let k=i;k<=n;k++)A[j][k]-=v*A[i][k]}}return A.map(a=>a[n])}
 const rows=D.rows.map(([model,method,a,sd])=>({model,method,family:model===1?1:0,x:a.slice(3,6),v:a.slice(3,6).map((x,j)=>x-a[j]),y:a.slice(6),sd:sd.slice(6)}));
 const methods=["persistence","historical","common","additive","nonlinear","sharedQuadratic"],grid=[100,10,1,.1,.01];
 function ridge(X,y,alpha){let mu=X[0].map((_,j)=>avg(X.map(x=>x[j]))),sd=mu.map((m,j)=>Math.sqrt(avg(X.map(x=>(x[j]-m)**2)))||1),Z=X.map(x=>x.map((v,j)=>(v-mu[j])/sd[j])),ym=avg(y),A=mu.map((_,i)=>mu.map((_,j)=>avg(Z.map(z=>z[i]*z[j]))+(i===j?alpha:0))),b=mu.map((_,i)=>avg(Z.map((z,j)=>z[i]*(y[j]-ym)))),beta=solve(A,b);return x=>ym+dot(beta,x.map((v,j)=>(v-mu[j])/sd[j]))}
 const quad=(x,v)=>[x,v,x*x,v*v,x*v],cubic=(x,v)=>[...quad(x,v),x**3,v**3,x*x*v,x*v*v];
 function features(w,j,m,g){let x=w.x[j],v=w.v[j],cat=g==="method"?range(D.models.length).map(k=>+(w.model===k)):range(D.methods.length).map(k=>+(w.method===k)),oth=range(3).filter(k=>k!==j),cross=w.v.flatMap((a,i)=>w.v.slice(i+1).map(b=>a*b)),base=[...quad(x,v),...cat];
 if(m==="common")return base;
 if(m.startsWith("shared")){let mu=avg(w.v),mx=avg(w.x),ms=avg(w.v.map(v=>v*v));return [...base,mx,mu,...(m==="sharedLinear"?[]:[mu*mu,mu*v,mx*mx]),...(m==="sharedDispersion"?[ms]:[])];}
 if(m==="additive"||m==="nonlinear")return [...base,...oth.map(k=>w.x[k]),...oth.map(k=>w.v[k]),...(m==="nonlinear"?cross:[])];
 let rich=[...cubic(x,v),...cat];if(m==="ownCubic")return rich;
 return [...rich,...oth.flatMap(k=>cubic(w.x[k],w.v[k])),...(m==="crossCubic"?cross:[])];
 }
 function fit(train,j,m,g,a){if(!train.length)throw Error("empty train");if(m==="persistence")return w=>w.x[j];let y=train.map(w=>w.y[j]-w.x[j]);if(m==="historical"){let z=avg(y);return w=>clip(w.x[j]+z)}if(m==="modelHistory"){let z=avg(y);return w=>{let a=train.filter(v=>v.model===w.model);return clip(w.x[j]+(a.length?avg(a.map(v=>v.y[j]-v.x[j])):z))}}let p=ridge(train.map(w=>features(w,j,m,g)),y,a);return w=>clip(w.x[j]+p(features(w,j,m,g)))}
 function outer(g,mode,mut){let out=[],groups=[...new Set(rows.map(w=>w[g]))];for(const k of groups){let train=rows.filter(w=>w[g]!==k),test=rows.filter(w=>w[g]===k).map(w=>mut?{...w,y:w.y.map(x=>100-x)}:w);
 for(let j=0;j<3;j++)for(const m of methods){function inner(a){let rr=[];for(const l of groups.filter(l=>l!==k)){let p=fit(train.filter(w=>w[g]!==l),j,m,g,a);for(const w of train.filter(w=>w[g]===l))rr.push(w.y[j]-p(w))}return rr}
 let a=1,res=[];if(g!=="family"){if(mode==="nested"&&!["persistence","historical","modelHistory"].includes(m)){let best=Infinity;for(const v of grid){let rr=inner(v),loss=avg(rr.map(x=>x*x));if(loss<best-1e-10){best=loss;a=v;res=rr}}}else res=inner(a)}
 let p=fit(train,j,m,g,a);for(const w of test){let point=p(w),pr=g==="family"?null:(1+res.filter(e=>Math.abs(clip(point+e)-w.x[j])>=5).length)/(2+res.length);out.push({design:g,mode,fold:k,model:w.model,method:w.method,task:j,predictor:m,alpha:a,point,pr,origin:w.x[j],actual:w.y[j],sd:w.sd[j],event:+(Math.abs(w.y[j]-w.x[j])>=5)})}}}return out}

 return Object.fromEntries(["method","model"].map(g=>{const rr=outer(g,"nested",false);return [g,Object.fromEntries(methods.map(m=>{const a=rr.filter(r=>r.predictor===m);return [m,{mse:avg(a.map(r=>(r.point-r.actual)**2)),log:avg(a.map(r=>-Math.log(r.event?r.pr:1-r.pr))),brier:avg(a.map(r=>(r.pr-r.event)**2)),penalties:Object.fromEntries(grid.map(v=>[v,a.filter(r=>r.alpha===v).length]))}]}))]}));
}

function experiment(D,run){
 const rows=[], avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
 for(const a of [.4,.8])for(const b of [.02,.1,.3])for(const c of [.1,1])for(const d of [.2,.8,.95])for(const L of [1,4,16]){
  const H=x=>{let lo=-1,hi=1;for(let j=0;j<54;j++){let m=(lo+hi)/2;if(Math.tanh(c*x+d*m)>m)lo=m;else hi=m}return (lo+hi)/2};
  let x=[.15],q=[.4],z=[.15],w=[.15],ef=0,ea=0,tf=0,ta=0;
  function hidden(hist,t,anchor){let start=Math.max(0,t-L),v=t<L?.4:anchor?H(hist[start]):0;for(let j=start;j<t;j++)v=Math.tanh(c*hist[j]+d*v);return v}
  for(let t=0;t<120;t++){const xn=Math.tanh(a*x[t]+b*q[t]);const qn=Math.tanh(c*x[t]+d*q[t]);const zn=Math.tanh(a*z[t]+b*hidden(z,t,false));const wn=Math.tanh(a*w[t]+b*hidden(w,t,true));tf=Math.max(tf,Math.abs(xn-Math.tanh(a*x[t]+b*hidden(x,t,false))));ta=Math.max(ta,Math.abs(xn-Math.tanh(a*x[t]+b*hidden(x,t,true))));ef=Math.max(ef,Math.abs(xn-zn));ea=Math.max(ea,Math.abs(xn-wn));x.push(xn);q.push(qn);z.push(zn);w.push(wn)}
  const k=a+b*c/(1-d),truncated=a+b*c*(1-d**L)/(1-d),anchored=truncated+b*c*d**L/(1-d);
  if(Math.abs(k-anchored)>1e-12)throw Error("DC mismatch");
  // Check fixed history equality for a grid of x, independent of whether x is a fixed point.
  let fixerr=0;for(let i=0;i<=20;i++){let u=-1+i/10;fixerr=Math.max(fixerr,Math.abs(hidden(Array(L+1).fill(u),L,true)-H(u)))}
  if(fixerr>1e-12)throw Error("fixed history mismatch");
  rows.push({a,b,c,d,L,k,truncated,anchored,ef,ea,tf,ta,fixerr,falseStable:k>1+1e-10&&truncated<1-1e-10});
 }
 let seed=20261205;function uniform(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
 const scenarios=[];for(let i=0;i<=64;i++){
  const E=i===0?D:{...D,rows:D.rows.map(([m,k,y,sd])=>[m,k,y.map((v,j)=>Math.max(0,Math.min(100,v+(2*uniform()-1)*sd[j]/Math.sqrt(3)))),sd])};scenarios.push({i,metrics:run(E)});
 }
 const summaries={};for(const g of ["method","model"]){summaries[g]={};for(const m of ["persistence","historical","common","additive","sharedQuadratic"]){summaries[g][m]={};for(const k of ["mse","log","brier"]){let v=scenarios.slice(1).map(s=>s.metrics[g][m][k]-s.metrics[g].nonlinear[k]);summaries[g][m][k]={nominal:scenarios[0].metrics[g][m][k]-scenarios[0].metrics[g].nonlinear[k],min:Math.min(...v),max:Math.max(...v),mean:avg(v),positive:v.filter(x=>x>0).length}}}}
 return {rows,scenarios,summaries,memorySummary:[1,4,16].map(L=>{let a=rows.filter(r=>r.L===L);return {L,n:a.length,falseStable:a.filter(r=>r.falseStable).length,anchoredFalseStable:a.filter(r=>r.k>1+1e-10&&r.anchored<1-1e-10).length,zeroMax:Math.max(...a.map(r=>r.ef)),anchorMax:Math.max(...a.map(r=>r.ea)),zeroMean:avg(a.map(r=>r.ef)),anchorMean:avg(a.map(r=>r.ea)),anchorBetter:a.filter(r=>r.ea<r.ef-1e-12).length,zeroForcedMax:Math.max(...a.map(r=>r.tf)),anchorForcedMax:Math.max(...a.map(r=>r.ta))}})};
}
function plot(R){const t=(x,y,s,n=14)=>`<text x="${x}" y="${y}" font-size="${n}" fill="#17242e">${s}</text>`;let o='<svg xmlns="http://www.w3.org/2000/svg" width="960" height="720" viewBox="0 0 960 720" font-family="sans-serif"><rect width="960" height="720" fill="white"/>'+t(20,32,"Equilibrium-anchored closure and full-refit sensitivity",23)+t(20,66,"A. Mean maximum rollout error (120 steps)",17);for(let i=0;i<3;i++){let r=R.memorySummary[i],y=90+i*68;o+=t(20,y+20,"L="+r.L);for(const [j,k] of ["zeroMean","anchorMean"].entries()){o+=`<rect x="140" y="${y+23*j}" width="${600*r[k]}" height="19" fill="${j?"#0072b2":"#d55e00"}"/>`+t(760,y+15+23*j,r[k].toFixed(4))}}o+=t(140,300,"Orange: zero reset; blue: equilibrium anchor")+t(20,342,"B. Held-method MSE advantage over nonlinear (baseline minus nonlinear)",17);let s=R.summaries.method,items=Object.keys(s),min=Math.min(0,...items.map(k=>s[k].mse.min)),max=Math.max(0,...items.map(k=>s[k].mse.max)),X=v=>220+(v-min)/(max-min)*650;o+=`<line x1="${X(0)}" x2="${X(0)}" y1="360" y2="625" stroke="#777" stroke-dasharray="5 3"/>`;for(let i=0;i<items.length;i++){let k=items[i],r=s[k].mse,y=392+i*49;o+=t(20,y+4,k)+`<line x1="${X(r.min)}" x2="${X(r.max)}" y1="${y}" y2="${y}" stroke="#0072b2" stroke-width="4"/><circle cx="${X(r.nominal)}" cy="${y}" r="5" fill="#17242e"/>`+t(220,y+20,`range [${r.min.toFixed(2)}, ${r.max.toFixed(2)}]; ${r.positive}/64 positive`,12)}o+=t(20,680,"Ranges over 64 refitted input scenarios, not confidence intervals.");return o+"</svg>\n"}
module.exports={run,experiment,plot};
if(require.main===module){const fs=require("fs"),p=require("path"),D=JSON.parse(fs.readFileSync(p.join(__dirname,"../2026-12-05-hankel-certification/input.json"),"utf8"));const R=experiment(D,run);fs.writeFileSync(p.join(__dirname,"results.json"),JSON.stringify(R,null,2)+"\n");fs.writeFileSync(p.join(__dirname,"results.svg"),plot(R));}
