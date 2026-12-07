// Run with Node from this directory. Inputs are adjacent archived milestones.
const fs=require('node:fs');
function run(sparse,dense,prior){
const pairs=[[0,0],[1,0],[0,1],[2,0],[1,1],[0,2],[3,0],[2,1],[1,2],[0,3]], add=(a,b)=>[a[0]+b[0],a[1]+b[1]],sub=(a,b)=>[a[0]-b[0],a[1]-b[1]],mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]],scale=(a,s)=>[a[0]*s,a[1]*s],norm=a=>Math.hypot(...a),conj=a=>[a[0],-a[1]];
function evalH(H,z){let p=[[1,0],z,mul(z,z),mul(mul(z,z),z)],q=p.map(conj);return H.reduce((a,c,i)=>add(a,mul(c,mul(p[pairs[i][0]],q[pairs[i][1]]))),[0,0]);}
function evalF(F,z){return F.map(c=>c.reduce((a,b,k)=>a+b*z[0]**pairs[k][0]*z[1]**pairs[k][1],0));}
function jac(F,z){return F.map(c=>[0,1].map(axis=>c.reduce((a,b,k)=>{const [i,j]=pairs[k],n=axis?j:i;return n?a+b*n*z[0]**(i-(axis===0?1:0))*z[1]**(j-(axis===1?1:0)):a},0)));}
function jnorm(J){let [a,b]=J[0],[c,d]=J[1],t=a*a+b*b+c*c+d*d,det=a*d-b*c;return Math.sqrt((t+Math.sqrt(Math.max(0,t*t-4*det*det)))/2);}
function C(F,r){return pairs.reduce((a,[i,j],k)=>i+j>=2?a+norm([F[0][k],F[1][k]])*(i+j)*(i+j-1)*r**(i+j-2)/2:a,0)}
const mv=(J,v)=>J.map(row=>row[0]*v[0]+row[1]*v[1]),margin=.01,groups=[],rows=[],checks={uniform:0,local:0,signed:0},violations={uniform:0,local:0,signed:0},horizons=[1,10,25,50,100,200];
for(const name of ["teacher","learned"])for(const offset of [0,.000025,.0001,.0004]){
const s=offset?sparse.models[name].families.find(x=>x.offset===offset).n:sparse.models[name].critical;
const F=(offset?dense.models[name].families.find(x=>x.offset===offset):dense.models[name].critical).corrected;
const old=prior.families.find(x=>x.name===name&&x.offset===offset);
if(!old.radii.find(x=>x.R===.05).invariant)throw Error("trapping failed");
for(const R of [.005,.01,.025,.05]){
const ubase=old.radii.find(x=>x.R>=R&&x.invariant),list=[],stats=horizons.map(h=>({h,actual:0,uniform:0,local:0,signed:0,uniformCount:0,localCount:0,signedCount:0}));
for(let p=0;p<16;p++){
const phase=p*2*Math.PI/16;let z=[R*Math.cos(phase),R*Math.sin(phase)],x=evalH(s.H,z),v=[0,0],b=0,a=0,u=0,active={uniform:true,local:true,signed:true},valid={uniform:0,local:0,signed:0},maxError=0;
for(let t=1;t<=200;t++){
const y=evalH(s.H,z),nz=mul(add(s.lam,scale(s.g,norm(z)**2)),z),ny=evalH(s.H,nz),E=sub(evalF(F,y),ny),J=jac(F,y),K=jnorm(J),ct=C(F,norm(y)+margin);
if(norm(nz)>.05+1e-12)throw Error("sparse orbit escaped");
if(active.uniform)u=ubase.K*u+ubase.eps;
if(active.local)a=K*a+norm(E)+ct*a*a;
if(active.signed){b=K*b+ct*(norm(v)+b)**2;v=add(mv(J,v),E);}
x=evalF(F,x);z=nz;const e=norm(sub(x,ny));maxError=Math.max(maxError,e);
const bounds={uniform:u,local:a,signed:norm(v)+b},hs=stats.find(j=>j.h===t);if(hs)hs.actual=Math.max(hs.actual,e);
for(const k of Object.keys(active)){
if(active[k]&&!(bounds[k]<=margin))active[k]=false;
if(active[k]){valid[k]=t;checks[k]++;if(e>bounds[k]+1e-12)violations[k]++;if(hs){hs[k]=Math.max(hs[k],bounds[k]);hs[k+"Count"]++;}}
}
}
const row={name,offset,R,phase,valid,maxError};rows.push(row);list.push(row);
}
const med=k=>{let x=list.map(r=>r.valid[k]).sort((a,b)=>a-b);return (x[7]+x[8])/2};
groups.push({name,offset,R,uniformRadius:ubase.R,median:{uniform:med("uniform"),local:med("local"),signed:med("signed")},stats});
}}
return {source:"03a79b2bd83849893d46d9cd6d6e0385c2b3c2bc",margin,steps:200,trajectoryCount:rows.length,checks,violations,groups,rows};
}
function plot(j){const g=j.groups.filter(x=>x.name==="teacher"&&x.offset===0);let s='<svg xmlns="http://www.w3.org/2000/svg" width="760" height="420" viewBox="0 0 760 420"><rect width="760" height="420" fill="white"/><g font-family="sans-serif" fill="#222"><text x="35" y="28" font-size="18" font-weight="bold">Trajectory-conditioned error tubes (teacher, critical)</text><text x="35" y="49" font-size="12">Median valid prediction horizon across 16 phases; cap = 200 updates</text>';for(let t=0;t<=200;t+=50){const y=340-t*1.25;s+=`<path d="M65 ${y} H735" stroke="#ddd"/><text x="55" y="${y+4}" text-anchor="end" font-size="12">${t}</text>`;}const colors=["#89939f","#D55E00","#0072B2"];for(let i=0;i<g.length;i++){const x=135+165*i;["uniform","local","signed"].forEach((k,m)=>{const h=g[i].median[k]*1.25;s+=`<rect x="${x-46+m*32}" y="${340-h}" width="29" height="${h}" fill="${colors[m]}"/><text x="${x-31+m*32}" y="${335-h}" font-size="10" text-anchor="middle">${g[i].median[k]}</text>`});s+=`<text x="${x}" y="362" font-size="12" text-anchor="middle">R=${g[i].R}</text>`;}["Uniform","Local scalar","Signed tangent"].forEach((k,m)=>{s+=`<rect x="${155+m*170}" y="389" width="12" height="12" fill="${colors[m]}"/><text x="${173+m*170}" y="400" font-size="12">${k}</text>`});return s+"</g></svg>\n";}
const inputs=["../2026-12-07-sparse-normal-form/results.json","../2026-12-07-compiled-center/results.json","../2026-12-07-bounded-sparse/results.json"].map(p=>JSON.parse(fs.readFileSync(p,'utf8')));const j=run(...inputs);fs.writeFileSync('results.json',JSON.stringify(j,null,2)+'\n');fs.writeFileSync('summary.svg',plot(j));
