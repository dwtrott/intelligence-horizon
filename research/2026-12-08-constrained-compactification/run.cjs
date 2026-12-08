// Frozen implementation. Run with node run.cjs; or invoke run().
function run(){
const systems=[[-.12,.07,.06,-.04,.03,-.02],[.08,-.13,-.04,.06,-.02,.03],[-.05,.05,.06,-.04,.03,-.02],[-.1,0,.05,0,-.02,0],[.05,.02,-.07,.04,.02,-.03],[-.06,.055,.06,.04,.03,.02],[.06,-.055,-.06,-.04,-.03,-.02]], noises=[1e-5,1e-4,1e-3], names=['full','ordinary','joint','cOnly','signOnly','null','persistence','historical'];
function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}}
const clip=(x,l,h)=>Math.max(l,Math.min(h,x)),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), feat=(x,y)=>[x*x,y*y,x**4,y**4,x**6], advance=(x,y,mu,w,idx)=>x+x*(1-x*x)*clip(mu+dot(w,idx.map(i=>feat(x,y)[i])),-.5,.5);
function truth(x,y,mu,s){return x+x*(1-x*x)*(mu+dot(s,[x*x,y*y,x**4,y**4,x**6,y**6]))}
function gram(data,idx){let n=idx.length,A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1e-9:0)),v=Array(n).fill(0); for(let [x,y,m,z] of data){let f=idx.map(i=>x*(1-x*x)*feat(x,y)[i]),r=z-x-x*(1-x*x)*m; for(let i=0;i<n;i++){v[i]+=f[i]*r;for(let j=0;j<n;j++)A[i][j]+=f[i]*f[j]}}return [A,v]}
function solve(A,v){let M=A.map((r,i)=>[...r,v[i]]),n=v.length;for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;[M[i],M[k]]=[M[k],M[i]];let d=M[i][i];for(let j=i;j<=n;j++)M[i][j]/=d;for(let k=0;k<n;k++)if(k!==i){let a=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=a*M[i][j]}}return M.map(r=>r[n])}
function constrained(A,v,ci,bi){ // q=(c,b); original theta=(c-b,b)
let G=[[A[0][0],A[0][1]-A[0][0]],[A[1][0]-A[0][0],A[0][0]-2*A[0][1]+A[1][1]]],g=[v[0],v[1]-v[0]],u=solve(G,g),cand=[];
if(u[0]>=ci[0]&&u[0]<=ci[1]&&u[1]>=bi[0]&&u[1]<=bi[1])cand.push(u);
for(let c of ci)if(Number.isFinite(c))cand.push([c,clip((g[1]-G[1][0]*c)/G[1][1],...bi)]);
for(let b of bi)if(Number.isFinite(b))cand.push([clip((g[0]-G[0][1]*b)/G[0][0],...ci),b]);
let obj=q=>dot(q,G.map(r=>dot(r,q)))-2*dot(g,q);cand.sort((a,b)=>obj(a)-obj(b));let q=cand[0];if(!q)throw Error('empty feasible set');return [q[0]-q[1],q[1]]}
const signInterval=i=>i[0]>0?[0,Infinity]:i[1]<0?[-Infinity,0]:[-Infinity,Infinity];
const signCert=i=>i[0]>0?1:i[1]<0?-1:0;
function interval(z1,z2,eta){let h=.16,n=x=>eta/(x**3*(1-x*x)),r1=4*.14*h*h+16*.06*h**4+n(2*h),r2=4*.06*h**4+(4*n(h)+n(2*h))/3,R=(4*z1-z2)/3;return [Math.max(z2-r1,R-r2),Math.min(z2+r1,R+r2)]}
let trials=[],checks=0,wrong=0,mutations=0; 
for(let si=0;si<systems.length;si++)for(let ni=0;ni<noises.length;ni++)for(let seed=0;seed<32;seed++){
let s=systems[si],eta=noises[ni],r=rng(17+100003*si+7907*ni+101*seed),t=rng(982451653+100003*si+7907*ni+101*seed),data=[],zs=[];
for(let j=0;j<160;j++){let x=1.8*r()-.9,y=1.8*r()-.9,m=[-.06,0,.06][Math.floor(3*r())];data.push([x,y,m,truth(x,y,m,s)+eta*(2*r()-1)])}
for(let h of [.16,.32]){let z=[];for(let y of [0,h]){let label=truth(h,y,0,s)+eta*(2*r()-1);data.push([h,y,0,label]);z.push((label-h)/(h**3*(1-h*h)))}zs.push(z)}
let ci=interval(zs[0][1],zs[1][1],eta),bi=interval(zs[0][1]-zs[0][0],zs[1][1]-zs[1][0],2*eta),c=s[0]+s[1],b=s[1];
for(let [i,v] of [[ci,c],[bi,b]]){checks++;if(i[0]>v+1e-10||i[1]<v-1e-10)throw Error('certificate violation');if(signCert(i)&&signCert(i)!==Math.sign(v))wrong++}
let [A,v]=gram(data,[0,1]),ordinary=solve(A,v),full=solve(...gram(data,[0,1,2,3])),own=solve(...gram(data,[0,2,4])),joint=constrained(A,v,ci,bi),co=constrained(A,v,ci,[-Infinity,Infinity]),sg=constrained(A,v,signInterval(ci),signInterval(bi)),ws=[full,ordinary,joint,co,sg,own],indices=[[0,1,2,3],[0,1],[0,1],[0,1],[0,1],[0,2,4]],mean=data.reduce((v,q)=>v+q[3],0)/data.length;
let metrics=names.map((n,i)=>({one:0,end:0,brier:0,cerr:i<6?Math.abs((i===5?ws[i][0]:ws[i][0]+ws[i][1])-c):null,berr:i<6?Math.abs((i===5?0:ws[i][1])-b):null,sign:i<6?Math.sign(i===5?ws[i][0]:ws[i][0]+ws[i][1]):null})),active=ws.slice(2,5).map(w=>Math.hypot(w[0]-ordinary[0],w[1]-ordinary[1])>1e-10);
for(let j=0;j<120;j++){let x0=1.8*t()-.9,y0=1.8*t()-.9,mu=[-.08,.04,.08][Math.floor(3*t())];
let forecast=()=>names.map((n,i)=>{if(i>=6)return i===6?[x0,x0]:[mean,mean];let x=x0,y=y0,first;for(let k=0;k<12;k++){let q=advance(x,y,mu,ws[i],indices[i]);y=.7*y+.3*x;x=q;if(k===0)first=x}return [first,x]});
let pred=forecast(),x=x0,y=y0,first;for(let k=0;k<12;k++){let q=truth(x,y,mu,s);y=.7*y+.3*x;x=q;if(k===0)first=x}let mutated=-x;let pred2=forecast(mutated);if(JSON.stringify(pred)!==JSON.stringify(pred2))throw Error('leakage');mutations+=names.length;
for(let i=0;i<names.length;i++){let [p,q]=pred[i],m=metrics[i];m.one+=(p-first)**2/120;m.end+=(q-x)**2/120;m.brier+=Number((Math.abs(q-x0)>=.05)!==(Math.abs(x-x0)>=.05))/120}
}
trials.push({si,ni,seed,ci,bi,c,b,cs:signCert(ci),bs:signCert(bi),active,ws,metrics});
}
function aggregate(rows){return names.map((name,i)=>{let vals=rows.map(r=>r.metrics[i]);let o={name};for(let key of ['one','end','brier','cerr','berr'])o[key]=vals[0][key]===null?null:vals.reduce((s,v)=>s+v[key],0)/vals.length; o.correctSign= i<6?rows.filter(r=>r.c!==0&&r.metrics[i].sign===Math.sign(r.c)).length:null;return o})}
let cells=[];for(let si=0;si<7;si++)for(let ni=0;ni<3;ni++){let rows=trials.filter(r=>r.si===si&&r.ni===ni);cells.push({si,ni,metrics:aggregate(rows),active:[0,1,2].map(i=>rows.filter(r=>r.active[i]).length),cCertified:rows.filter(r=>r.cs).length,bCertified:rows.filter(r=>r.bs).length})}
let boot=rng(16411),diffs=[];for(let j=0;j<1000;j++){let sums=[0,0,0];for(let cell of cells){let rows=trials.filter(r=>r.si===cell.si&&r.ni===cell.ni);for(let k=0;k<32;k++){let r=rows[Math.floor(32*boot())];for(let i=0;i<3;i++)sums[i]+=(r.metrics[1].end-r.metrics[i+2].end)/trials.length}}diffs.push(sums)}
let bootstrap=[0,1,2].map(i=>{let a=diffs.map(d=>d[i]).sort((x,y)=>x-y);return [a[25],a[975]]});
let summary={names,systems,noises,trials:trials.length,trajectories:trials.length*120,checks,wrong,mutations,overall:aggregate(trials),cells,bootstrap,cCertified:trials.filter(r=>r.cs).length,bCertified:trials.filter(r=>r.bs).length,active:[0,1,2].map(i=>trials.filter(r=>r.active[i]).length)};
let bars=summary.overall.map((r,i)=>{let x=220+Math.max(0,(Math.log10(r.end)+7)/7)*460,y=70+i*42;return '<text x="205" y="'+(y+4)+'" text-anchor="end">'+r.name+'</text><rect x="220" y="'+(y-10)+'" width="'+(x-220)+'" height="20" fill="#356b91"/><text x="'+(x+5)+'" y="'+(y+4)+'">'+r.end.toExponential(3)+'</text>'}).join('');
let svg='<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450"><rect width="800" height="450" fill="white"/><g font-family="sans-serif" font-size="13" fill="#222"><text x="20" y="25" font-size="19">Held-out 12-step MSE: joint compactification</text><text x="20" y="44">Constructed systems; 80,640 trajectories; log scale</text>'+bars+Array.from({length:8},(_,i)=>'<text x="'+(220+i*460/7)+'" y="419" text-anchor="middle">10^'+(i-7)+'</text>').join('')+'</g></svg>';
return {summary,trials,svg};
}
if(typeof module!=='undefined')module.exports=run;
if(typeof require!=='undefined'&&typeof module!=='undefined'&&require.main===module){const fs=require('fs');const r=run();for(const k of ['summary','trials'])fs.writeFileSync(k+'.json',JSON.stringify(r[k]));fs.writeFileSync('forecast.svg',r.svg);}
