function run(){
 const avg=a=>a.reduce((s,x)=>s+x,0)/a.length, clip=x=>Math.max(.000001,Math.min(.999999,x)),logit=x=>Math.log(clip(x)/(1-clip(x))),sig=x=>1/(1+Math.exp(-x));
 function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return (s+.5)/4294967296}}
 function panel(seed,effect,noise){let r=rng(seed),normal=()=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r()),rows=[];
 for(let g=0;g<3;g++)for(let j=0;j<9;j++){let x=Array.from({length:7},()=>.2+.6*r()), prev=null,obs=null;
 for(let t=0;t<12;t++){let cur=x.map(v=>clip(v+noise*normal()));let u=Math.sin(t*.7)+.15*(g-1);if(t>=2){let p=obs,pp=prev;rows.push({g,j,t:t-1,y:cur[0],base:p[0],lag:pp[0],u:Math.sin((t-1)*.7)+.15*(g-1),a:p[1]-.5,b:p[2]-.5});}prev=obs;obs=cur;
 x=x.map((v,i)=>sig(logit(v)+.025*(i-3)+.012*(g-1)+.04*u+(i===0?effect*(2*(x[1]-.5)+2*(x[2]-.5)+8*(x[1]-.5)*(x[2]-.5)):0)+.015*normal()));}}
 return rows;}
 function feat(r,m){let a=r.base,b=r.base-r.lag;let z=[a,b,r.u,r.t/12,a*a,a*r.u];if(m>0)z.push(r.a,r.b);if(m>1)z.push(r.a*r.b);return z}
 function fit(rows,m,lam){let X=rows.map(r=>feat(r,m)),p=X[0].length,mu=X[0].map((_,j)=>avg(X.map(x=>x[j]))),sd=mu.map((v,j)=>Math.max(1e-9,Math.sqrt(avg(X.map(x=>(x[j]-v)**2))))),enc=x=>[1,...x.map((v,j)=>(v-mu[j])/sd[j])],n=p+1,A=Array.from({length:n},()=>Array(n+1).fill(0));
 for(let k=0;k<X.length;k++){let z=enc(X[k]),y=rows[k].y-rows[k].base;for(let i=0;i<n;i++){A[i][n]+=z[i]*y;for(let j=0;j<n;j++)A[i][j]+=z[i]*z[j]}}for(let i=1;i<n;i++)A[i][i]+=lam;
 for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[k][i]))k=j;[A[i],A[k]]=[A[k],A[i]];let v=A[i][i];for(let j=i;j<=n;j++)A[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){let v=A[k][i];for(let j=i;j<=n;j++)A[k][j]-=v*A[i][j]}}
 return r=>clip(r.base+enc(feat(r,m)).reduce((s,v,i)=>s+v*A[i][n],0));}
 const mse=(rows,f)=>avg(rows.map(r=>(f(r)-r.y)**2));
 function score(rows){let losses=Array.from({length:6},()=>[]);for(let g=0;g<3;g++)for(let t of [5,7,9]){let tr=rows.filter(r=>r.g!==g&&r.t<t),te=rows.filter(r=>r.g===g&&r.t===t),dr=avg(tr.map(r=>r.y-r.base));let f=[r=>r.base,r=>(r.base+r.lag)/2,r=>clip(r.base+dr)];
 for(let m=0;m<3;m++){let best=Infinity,bl=1;for(let lam of [.1,10,100]){let v=[];for(let h=0;h<3;h++)if(h!==g){let a=tr.filter(r=>r.g!==h&&r.t<t-1),b=tr.filter(r=>r.g===h&&r.t===t-1);v.push(mse(b,fit(a,m,lam)))}let q=avg(v);if(q<best){best=q;bl=lam}}f.push(fit(tr,m,bl))}f.forEach((fn,i)=>losses[i].push(mse(te,fn)));}let a=losses.map(avg);return {loss:a,improvement:1-Math.min(a[4],a[5])/Math.min(...a.slice(0,4)),product:1-a[5]/a[4]};}
 function wilson(k,n){let p=k/n,z=1.95996398454,d=1+z*z/n,c=(p+z*z/(2*n))/d,h=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return [Math.max(0,c-h),Math.min(1,c+h)]}
 let threshold=Math.max(0,...Array.from({length:100},(_,i)=>score(panel(1000+i,0,.013)).improvement));let results=[];
 for(let noise of [0,.013])for(let effect of [0,.1,.3,.6]){let a=Array.from({length:200},(_,i)=>score(panel(100000+10000*(noise>0)+1000*Math.round(effect*10)+i,effect,noise)));let k=a.filter(x=>x.improvement>threshold).length;results.push({noise,effect,k,n:200,interval:wilson(k,200),mse:a[0].loss.map((_,j)=>avg(a.map(x=>x.loss[j]))),meanProductGain:avg(a.map(x=>x.product))});}
 return {threshold,methods:['persistence','mean2','drift','own','additive','product'],results,gate:results.find(x=>x.noise===.013&&x.effect===0).interval[1]<=.05&&results.find(x=>x.noise===.013&&x.effect===.3).interval[0]>=.8};}
if(typeof module!=='undefined')module.exports={run};
if(typeof require!=='undefined'&&require.main===module)console.log(JSON.stringify(run(),null,2));