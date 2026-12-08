const pairs=[[0,0],[1,0],[0,1],[2,0],[1,1],[0,2],[3,0],[2,1],[1,2],[0,3]],add=(a,b)=>[a[0]+b[0],a[1]+b[1]],sub=(a,b)=>[a[0]-b[0],a[1]-b[1]],mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]],scale=(a,s)=>[a[0]*s,a[1]*s],abs=a=>Math.hypot(...a),conj=a=>[a[0],-a[1]],I=[0,1];
function norm2(a,b){const t=abs(a)**2+abs(b)**2,d=a[0]*b[1]-a[1]*b[0];return Math.sqrt((t+Math.sqrt(Math.max(0,t*t-4*d*d)))/2)}
function evalH(H,z){const p=[[1,0],z,mul(z,z),mul(mul(z,z),z)],q=p.map(conj);return H.reduce((a,c,i)=>add(a,mul(c,mul(p[pairs[i][0]],q[pairs[i][1]]))),[0,0]);}
function evalF(F,z){return F.map(c=>c.reduce((a,b,k)=>a+b*z[0]**pairs[k][0]*z[1]**pairs[k][1],0));}
function horner(c,r){let p=0;for(let i=c.length-1;i>=0;i--)p=p*r+c[i];return p}
function run(sparse,dense,prior,tube){
const rows=[],groups=[],margin=.01,T=200,keys=["uniform","local","signed","cheapDense","latent"],checks={cheapDense:0,latent:0},violations={cheapDense:0,latent:0},maxExcess={cheapDense:0,latent:0},grid=[.005,.01,.015,.02,.025,.03,.035,.04,.045,.05,.06,.075,.1],chartInfo=[];
for(const name of ["teacher","learned"])for(const offset of [0,.000025,.0001,.0004]){
const n=offset?sparse.models[name].families.find(x=>x.offset===offset).n:sparse.models[name].critical;
const F=(offset?dense.models[name].families.find(x=>x.offset===offset):dense.models[name].critical).corrected;
const old=prior.families.find(x=>x.name===name&&x.offset===offset), rr=old.radii.find(x=>x.R===.05);if(!rr.invariant)throw Error("trapping failed");
const d=rr.residualByDegree, hc=[0,1,0,0],fc=[0,0,0];
if(abs(sub(n.H[1],[1,0]))>0||abs(n.H[0])>0||abs(n.H[2])>0)throw Error("nonidentity linear decoder");
for(let k=3;k<pairs.length;k++){let j=pairs[k][0]+pairs[k][1];hc[j]+=abs(n.H[k]);fc[j-1]+=j*abs([F[0][k],F[1][k]]);}
const q=r=>2*hc[2]*r+3*hc[3]*r*r;
const l=abs(n.lam);fc[0]=norm2([F[0][1],F[1][1]],[F[0][2],F[1][2]]);
const charts=grid.map(R=>{const Q=q(R),s=R*R,K=norm2(add(n.lam,scale(n.g,3*s)),mul(I,add(n.lam,scale(n.g,s))));
return {R,Q,chord:(K-l)/s,high:d.slice(4).reduce((a,v,i)=>a+v*R**i,0),floor:horner(d.slice(0,4),R)};}).filter(c=>c.Q<1);
chartInfo.push({name,offset,hc,fc,d,charts});
for(const R of [.005,.01,.025,.05]){
const list=[],stats=[1,10,25,50,100,200].map(h=>({h,cheapDense:{count:0,maxBound:0,maxObserved:0},latent:{count:0,maxBound:0,maxObserved:0}}));
for(let p=0;p<16;p++){
const phase=p*2*Math.PI/16,oldrow=tube.rows.find(x=>x.name===name&&x.offset===offset&&x.R===R&&Math.abs(x.phase-phase)<1e-12);if(!oldrow)throw Error("missing baseline row");
let z=[R*Math.cos(phase),R*Math.sin(phase)],x=evalH(n.H,z),a=0,b=0,onA=true,onB=true,valid={...oldrow.valid,cheapDense:0,latent:0},maxActual=0,selected={};
for(let t=1;t<=T;t++){
const r=abs(z),nz=mul(add(n.lam,scale(n.g,r*r)),z),nr=abs(nz);if(nr>.05+1e-12)throw Error("sparse escape");
let ba=Infinity,bb=Infinity;
if(onA){a=horner(fc,horner(hc,r)+margin)*a+horner(d,r);ba=a;if(ba>margin||!Number.isFinite(ba))onA=false;}
if(onB){
let best=Infinity,chosen=null;
for(const c of charts){
const rad=r+b;if(rad>c.R)continue;
const rad2=rad*rad, K=l+Math.max(0,c.chord)*rad2;
const next=K*b+(c.floor+c.high*rad2*rad2)/(1-c.Q);
if(nr+next>c.R)continue;
if(next<best){best=next;chosen=c;}
}
if(chosen){b=best;bb=(1+q(nr+b))*b;if(bb>margin||!Number.isFinite(bb))onB=false;else selected[chosen.R]=(selected[chosen.R]||0)+1;}
else onB=false;
}
x=evalF(F,x);z=nz;const e=abs(sub(x,evalH(n.H,z)));maxActual=Math.max(maxActual,e);
const hs=stats.find(h=>h.h===t);
for(const [k,on,bound] of [["cheapDense",onA,ba],["latent",onB,bb]])if(on){valid[k]=t;checks[k]++;maxExcess[k]=Math.max(maxExcess[k],e-bound);if(e>bound+1e-12)violations[k]++;if(hs){let a=hs[k];a.count++;a.maxBound=Math.max(a.maxBound,bound);a.maxObserved=Math.max(a.maxObserved,e);}}
}
const row={name,offset,R,phase,valid,selected,maxActual};list.push(row);rows.push(row);
}
const med=k=>{const v=list.map(x=>x.valid[k]).sort((a,b)=>a-b);return (v[7]+v[8])/2};
groups.push({name,offset,R,median:Object.fromEntries(keys.map(k=>[k,med(k)])),full:Object.fromEntries(keys.map(k=>[k,list.filter(x=>x.valid[k]===T).length])),stats});
}}
const full=Object.fromEntries(keys.map(k=>[k,rows.filter(x=>x.valid[k]===T).length]));
const compare=(a,b)=>({longer:rows.filter(x=>x.valid[a]>x.valid[b]).length,equal:rows.filter(x=>x.valid[a]===x.valid[b]).length,shorter:rows.filter(x=>x.valid[a]<x.valid[b]).length});
return {parent:"b266bf058d9f87f31df936537b1f073bd1a83cbd",steps:T,margin,full,checks,violations,maxExcess,compare:{cheapVsUniform:compare("cheapDense","uniform"),latentVsCheap:compare("latent","cheapDense"),latentVsSigned:compare("latent","signed")},chartInfo,groups,rows};
}
function plot(j){
let s='<svg xmlns="http://www.w3.org/2000/svg" width="800" height="440" viewBox="0 0 800 440"><rect width="800" height="440" fill="white"/><g font-family="sans-serif" fill="#222"><text x="32" y="30" font-size="20" font-weight="bold">Offline-compiled error certificates</text><text x="32" y="52" font-size="13">Median valid horizon, teacher critical map (16 phases per radius; cap 200)</text>';
const g=j.groups.filter(x=>x.name==="teacher"&&x.offset===0),keys=["uniform","signed","cheapDense","latent"],labels=["Uniform","Signed (reference)","Cheap dense bound","Latent bound"],cols=["#9aa0a6","#0072b2","#d55e00","#009e73"];
for(let t=0;t<=200;t+=50){let y=345-t*1.3;s+='<path d="M60 '+y+' H780" stroke="#ddd"/><text x="50" y="'+(y+4)+'" font-size="12" text-anchor="end">'+t+'</text>'}
g.forEach((r,i)=>{const x=145+180*i;keys.forEach((k,m)=>{const h=r.median[k]*1.3;s+='<rect x="'+(x-63+m*32)+'" y="'+(345-h)+'" width="28" height="'+h+'" fill="'+cols[m]+'"/><text x="'+(x-49+m*32)+'" y="'+(340-h)+'" text-anchor="middle" font-size="11">'+r.median[k]+'</text>'});s+='<text x="'+x+'" y="367" text-anchor="middle" font-size="13">R='+r.R+'</text>'});
keys.forEach((k,i)=>{s+='<rect x="'+(40+190*i)+'" y="395" width="12" height="12" fill="'+cols[i]+'"/><text x="'+(58+190*i)+'" y="406" font-size="12">'+labels[i]+'</text>'});return s+'</g></svg>\n';
}
if(typeof module!=="undefined")module.exports={run,plot};
if(typeof require!=="undefined"&&require.main===module){const fs=require("node:fs"),p=require("node:path"),read=x=>JSON.parse(fs.readFileSync(p.join(__dirname,x),"utf8"));const j=run(read("../2026-12-07-sparse-normal-form/results.json"),read("../2026-12-07-compiled-center/results.json"),read("../2026-12-07-bounded-sparse/results.json"),read("../2026-12-07-trajectory-tube/results.json"));fs.writeFileSync(p.join(__dirname,"results.json"),JSON.stringify(j,null,2)+"\n");fs.writeFileSync(p.join(__dirname,"summary.svg"),plot(j));}
