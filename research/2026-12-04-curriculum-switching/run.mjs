function calculate(){
const a=.5, ms=[1,2,3,4], rows=[], critical=[], scaling=[];
const A=k=>[[a,0],[k,a]],B=k=>[[a,k],[0,a]];
const mv=(M,x)=>M.map(r=>r[0]*x[0]+r[1]*x[1]);
const mm=(A,B)=>A.map(r=>[r[0]*B[0][0]+r[1]*B[1][0],r[0]*B[0][1]+r[1]*B[1][1]]);
const rho=M=>{const tr=M[0][0]+M[1][1],disc=(M[0][0]-M[1][1])**2+4*M[0][1]*M[1][0];return (tr+Math.sqrt(Math.max(0,disc)))/2};
const threshold=m=>(1-a**(2*m))/(m*a**(m-1));
const multiplier=(m,k)=>{const d=a**m,e=m*k*a**(m-1);return (2*d*d+e*e+e*Math.sqrt(e*e+4*d*d))/2};
function word(m,k){return [...Array(m).fill(A(k)),...Array(m).fill(B(k))]}
function update(x,seq){let D=[[1,0],[0,1]];for(const M of seq){x=mv(M,x).map(Math.tanh);D=mm(M.map((r,i)=>r.map(v=>v*(1-x[i]**2))),D)}return {x,D}}
function solve(m,k,start){let x=start, seq=word(m,k),n=0,err=Infinity;for(;n<100000;n++){let y=update(x,seq).x;err=Math.max(...x.map((v,i)=>Math.abs(v-y[i])));x=y;if(err<1e-12)break}const z=update(x,seq);return {x,amplitude:Math.hypot(...x),residual:Math.max(...x.map((v,i)=>Math.abs(v-z.x[i]))),rho:rho(z.D),iterations:n+1,converged:err<1e-12}}
for(const m of ms){
 const kc=threshold(m),d=a**m,e=m*kc*a**(m-1),v0=[1-d*d,e*d],vn=Math.hypot(...v0),v=v0.map(x=>x/vn);
 let p=v.slice(),q=[0,0];for(const M of word(m,kc)){p=mv(M,p);q=mv(M,q).map((x,i)=>x-p[i]**3/3)}
 const cubic=v[0]*q[0]+v[1]*q[1],slope=(e+(e*e+2*d*d)/Math.sqrt(e*e+4*d*d))*m*a**(m-1);
 critical.push({m,kc,cubic,slope,v,criticalMultiplier:multiplier(m,kc)});
 for(let i=0;i<=100;i++){const k=i*.025,r=multiplier(m,k);let branch=k>kc+.005?solve(m,k,[1,1]):null;rows.push({m,k,multiplier:r,perStepLogGrowth:Math.log(r)/(2*m),branch})}
 for(const offset of [.001,.0001,.00001]){const predicted=Math.sqrt(-slope*offset/cubic),z=solve(m,kc+offset,v.map(x=>predicted*x));scaling.push({m,offset,predicted,...z,ratio:z.amplitude/predicted})}
}
const matched=[1,2].map(m=>({m,k:.85,kc:threshold(m),multiplier:multiplier(m,.85),perStepLogGrowth:Math.log(multiplier(m,.85))/(2*m),branch:m===1?solve(m,.85,[1,1]):null}));
const solved=[...rows.filter(r=>r.branch).map(r=>r.branch),...scaling];
if(critical.some(c=>!(c.cubic<0)||Math.abs(c.criticalMultiplier-1)>1e-12)||solved.some(b=>b.converged&&(!(b.rho<1)||b.residual>1e-11)))throw Error("verification failed");
return {a,critical,matched,rows,scaling,verification:{grid:rows.length,branches:solved.length,converged:solved.filter(b=>b.converged).length,maxResidual:Math.max(...solved.filter(b=>b.converged).map(b=>b.residual)),stableConverged:solved.filter(b=>b.converged&&b.rho<1).length}}
}
function plot(r){
const colors=["#0072B2","#D55E00","#009E73","#CC79A7"], W=850,H=390;
const X=k=>65+ k/2.5*330, Y=y=>315-(y+.8)/1.8*275, X2=k=>480+k/2.5*330,Y2=y=>315-y/1.5*275;
let s=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" font-size="12" fill="#202124"><text x="65" y="23" font-size="16">A. Per-update Floquet growth</text><text x="480" y="23" font-size="16">B. Stable periodic branch amplitude</text>`;
for(const v of [-.8,-.6,-.4,-.2,0,.2,.4,.6,.8,1])s+=`<path d="M65 ${Y(v)}H395" stroke="${v===0?"#333":"#ddd"}"/><text x="58" y="${Y(v)+4}" text-anchor="end">${v.toFixed(1)}</text>`;
for(const v of [0,.5,1,1.5])s+=`<path d="M480 ${Y2(v)}H810" stroke="#ddd"/><text x="473" y="${Y2(v)+4}" text-anchor="end">${v.toFixed(1)}</text>`;
for(const k of [0,.5,1,1.5,2,2.5])for(const x of [X(k),X2(k)])s+=`<text x="${x}" y="334" text-anchor="middle">${k}</text>`;
for(const c of r.critical){let rows=r.rows.filter(x=>x.m===c.m),col=colors[c.m-1];s+=`<path d="M${rows.map(x=>`${X(x.k)},${Y(x.perStepLogGrowth)}`).join(" L")}" fill="none" stroke="${col}" stroke-width="2"/><path d="M${X(c.kc)} 40V315" stroke="${col}" stroke-dasharray="3 5" opacity=".55"/>`;let p=[[c.kc,0],...rows.filter(x=>x.branch?.converged).map(x=>[x.k,x.branch.amplitude])];s+=`<path d="M${p.map(([k,v])=>`${X2(k)},${Y2(v)}`).join(" L")}" stroke="${col}" stroke-width="2" fill="none"/><text x="${70+(c.m-1)*190}" y="378" fill="${col}">m=${c.m}, threshold ${c.kc.toFixed(4)}</text>`}
s+=`<text x="230" y="352" text-anchor="middle">Interaction gain k</text><text x="645" y="352" text-anchor="middle">Interaction gain k</text></g></svg>`;return s
}
const r=calculate(); if(JSON.stringify(r)!==JSON.stringify(calculate()))throw Error("repeat mismatch");
const fs=await import("node:fs"); fs.writeFileSync(new URL("results.json",import.meta.url),JSON.stringify(r,null,2)+"\n"); fs.writeFileSync(new URL("switching.svg",import.meta.url),plot(r)+"\n");
