function run(input){
 const add=(a,b)=>[a[0]+b[0],a[1]+b[1]], sub=(a,b)=>[a[0]-b[0],a[1]-b[1]],mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]],conj=a=>[a[0],-a[1]],sc=(a,s)=>[a[0]*s,a[1]*s],abs=a=>Math.hypot(...a),div=(a,b)=>sc(mul(a,conj(b)),1/abs(b)**2),pow=(a,n)=>{let r=[1,0];while(n--)r=mul(r,a);return r};
 const ij=[[0,0],[1,0],[0,1],[2,0],[1,1],[0,2],[3,0],[2,1],[1,2],[0,3]],idx=(j,k)=>ij.findIndex(p=>p[0]===j&&p[1]===k),zero=()=>ij.map(()=>[0,0]),plus=(a,b)=>a.map((v,i)=>add(v,b[i])),scale=(p,a)=>p.map(v=>mul(v,a)),mon=(i,a)=>{let p=zero();p[i]=a;return p},product=(p,q)=>{let r=zero();for(let i=0;i<10;i++)for(let j=0;j<10;j++){let a=ij[i][0]+ij[j][0],b=ij[i][1]+ij[j][1];if(a+b<=3){let k=idx(a,b);r[k]=add(r[k],mul(p[i],q[j]));}}return r},pc=(p)=>ij.map(([j,k])=>conj(p[idx(k,j)])),degree=(p,n)=>p.map((v,i)=>ij[i][0]+ij[i][1]===n?v:[0,0]),ppow=(p,n)=>{let r=mon(0,[1,0]);while(n--)r=product(r,p);return r},compose=(p,z,w)=>p.reduce((r,c,i)=>plus(r,scale(product(ppow(z,ij[i][0]),ppow(w,ij[i][1])),c)),zero());
 function evaluate(p,z){let w=conj(z),r=[0,0];for(let i=0;i<10;i++)r=add(r,mul(p[i],mul(pow(z,ij[i][0]),pow(w,ij[i][1]))));return r;}
 function dense(C,z){const [u,v]=z,U=u*u,V=v*v,W=u*v,T=U*u,M=U*v,N=u*V,S=V*v;return C.map(c=>c[1]*u+c[2]*v+c[3]*U+c[4]*W+c[5]*V+c[6]*T+c[7]*M+c[8]*N+c[9]*S);}
 function compile(C,lam){
  const z=mon(1,[1,0]),w=mon(2,[1,0]),u=scale(plus(z,w),[.5,0]),v=scale(plus(z,scale(w,[-1,0])),[0,-.5]);
  const F=compose(C[0].map((x,i)=>[x,C[1][i]]),u,v),F2=degree(F,2),F3=degree(F,3),den=(j,k)=>sub(mul(pow(lam,j),pow(conj(lam),k)),lam);
  const h2=F2.map((c,i)=>ij[i][0]+ij[i][1]===2?div(c,den(...ij[i])):[0,0]);
  const H2=plus(z,h2),K=plus(F3,degree(compose(F2,H2,pc(H2)),3)),g=K[7];
  const h3=K.map((c,i)=>ij[i][0]+ij[i][1]===3&&i!==7?div(c,den(...ij[i])):[0,0]);
  const H=plus(H2,h3),G=plus(mon(1,lam),mon(7,g));
  const residual=plus(compose(F,H,pc(H)),scale(compose(H,G,pc(G)),[-1,0]));
  return {lam,g,H,residual:Math.max(...residual.map(abs)),minDen:Math.min(...[3,4,5,6,8,9].map(i=>abs(den(...ij[i])))),maxDecoder:Math.max(...H.map(abs)),d:mul(conj(lam),g)[0]};
 }
 function sparse(n,z){let r2=z[0]*z[0]+z[1]*z[1];return mul(add(n.lam,sc(n.g,r2)),z);}
 function simulate(f,n,phase,mode){let z=[.01*Math.cos(phase),.01*Math.sin(phase)];if(mode==="dense")z=evaluate(n.H,z);let sum=0,turn=0,count=0,escape=null,prev=mode==="dense"?z:evaluate(n.H,z);for(let i=0;i<240000;i++){z=mode==="dense"?dense(f.corrected,z):sparse(n,z);let r=abs(z);if(!Number.isFinite(r)||r>.5){escape=i+1;break;}if(i>=200000){const obs=mode==="dense"?z:evaluate(n.H,z);sum+=abs(obs)**2;const a=mul(obs,conj(prev));turn+=Math.atan2(a[1],a[0]);prev=obs;count++;}else if(i===199999)prev=mode==="dense"?z:evaluate(n.H,z);}
 return {phase,mode,escape,count,rms:count?Math.sqrt(sum/count):null,meanPhase:count?turn/count:null};}
 const out={source:"49a4badb2cb15a47bc923cd7b1a7a6108308c3c2",models:{}};
 for(const [name,m] of Object.entries(input.models)){
  const n=compile(m.critical.corrected,m.critical.lambda),errors=[];
  for(const radius of [.0005,.001,.002,.004]){let error=0;for(let i=0;i<64;i++){const z=[radius*Math.cos(i*Math.PI/32),radius*Math.sin(i*Math.PI/32)];error=Math.max(error,abs(sub(dense(m.critical.corrected,evaluate(n.H,z)),evaluate(n.H,sparse(n,z)))));}errors.push({radius,error});}
  let families=m.families.map(f=>{const n=compile(f.corrected,f.lambda);let rows=[];for(const phase of [0,Math.PI/2])for(const mode of ["dense","sparse"])rows.push(simulate(f,n,phase,mode));const avg=(mode,k)=>rows.filter(r=>r.mode===mode).reduce((s,r)=>s+r[k]/2,0);const rmsDense=avg("dense","rms"),rmsSparse=avg("sparse","rms"),phaseDense=avg("dense","meanPhase"),phaseSparse=avg("sparse","meanPhase");return {offset:f.offset,n,rows,rmsDense,rmsSparse,phaseDense,phaseSparse,relativeRmsError:rmsSparse/rmsDense-1,relativePhaseError:phaseSparse/phaseDense-1};});
  out.models[name]={critical:n,errors,families};
 }
 return out;
}
function plot(o){
 let s=`<svg xmlns="http://www.w3.org/2000/svg" width="780" height="420" viewBox="0 0 780 420"><rect width="780" height="420" fill="white"/><g font-family="sans-serif" fill="#222"><text x="30" y="28" font-size="18" font-weight="bold">Sparse resonant cubic: decoded amplitude and phase error</text><text x="30" y="49" font-size="12">Relative to dense corrected cubic; two fixed initial phases, positive offsets</text>`;
 const rows=o.models.teacher.families.filter(r=>r.offset>0), all=Object.values(o.models).flatMap(m=>m.families.filter(r=>r.offset>0));const M=Math.max(...all.flatMap(r=>[Math.abs(r.relativeRmsError),Math.abs(r.relativePhaseError)]))*1.1;let Y=v=>220-v/M*135;
 for(let i=-2;i<=2;i++){let v=i*M/2;s+=`<line x1="80" x2="720" y1="${Y(v)}" y2="${Y(v)}" stroke="#ddd"/><text x="72" y="${Y(v)+4}" text-anchor="end" font-size="11">${(100*v).toFixed(2)}%</text>`;}
 rows.forEach((r,i)=>s+=`<text x="${180+i*220}" y="380" text-anchor="middle" font-size="12">${r.offset}</text>`);
 for(const [name,m] of Object.entries(o.models))for(const [key,col] of [["relativeRmsError","#0072b2"],["relativePhaseError","#d55e00"]]){const v=m.families.filter(r=>r.offset>0);s+=`<path d="${v.map((r,i)=>`${i?'L':'M'}${180+i*220} ${Y(r[key])}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2.5" ${name==="learned"?'stroke-dasharray="5 4"':''}/>`;v.forEach((r,i)=>s+=`<circle cx="${180+i*220}" cy="${Y(r[key])}" r="4" fill="${col}"/>`);}
 return s+`<text x="80" y="400" fill="#0072b2" font-size="12">Amplitude</text><text x="180" y="400" fill="#d55e00" font-size="12">Phase advance</text><text x="320" y="400" font-size="12">Solid: teacher; dashed: learned</text></g></svg>\n`;
}
if(require.main===module){const fs=require('fs'),p=require('path');const input=JSON.parse(fs.readFileSync(process.argv[2]||p.join(__dirname,'../2026-12-07-compiled-center/results.json'),'utf8'));const o=run(input);fs.writeFileSync(p.join(__dirname,'results.json'),JSON.stringify(o,null,2)+'\n');fs.writeFileSync(p.join(__dirname,'summary.svg'),plot(o));}
module.exports={run,plot};
