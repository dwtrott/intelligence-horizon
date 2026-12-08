"use strict";
const cases=[
["zero",[],[]],["one",[.7],[.12]],
["same separated",[.3,.9],[.12,.08]],["same close",[.7,.72],[.12,.08]],
["signed separated",[.3,.9],[.12,-.12]],["signed close",[.7,.72],[.12,-.12]]];
const a=.08,A=[.01,.02,.04,.08],N=[1e-9,1e-7,1e-5],K=[1,2,4],T=[1,2,3,4,6,8,12,16],reps=32;
let state=0x29ff0291;
function rand(){state^=state<<13;state^=state>>>17;state^=state<<5;return (state>>>0)/4294967296}
function sum(x){return x.reduce((s,v)=>s+v,0)}
function S(t,r){let s=0,p=1;for(let i=0;i<t;i++){s+=p;p*=r}return s}
function q(t,p,b){return (a+sum(b))*t-sum(p.map((r,j)=>b[j]*S(t,r)))}
function bounds(d){let X=d,Y=0,U=0,V=0,W=0;const w=[0];for(let t=1;t<=16;t++){let g=X*(.08*X*X+.24*Y);[X,Y,U,V,W]=[Math.min(1,X+g),Math.max(Y,X*X),U+g,Math.max(V,U*(X+d)),W+.08*U*(X*X+X*d+d*d)+.24*(U*Y+d*V)+.08*X**5+.24*X**3*Y];w.push(W)}return w}
function simulate(p,b,d){let x=d,y=p.map(()=>0);let out=[d];for(let t=1;t<=16;t++){let xn=x+x*(1-x*x)*(a*x*x+sum(y.map((v,j)=>v*b[j])));y=y.map((v,j)=>p[j]*v+(1-p[j])*x*x);x=xn;out.push(x)}return out}
function sv(h){let [x,y,z]=h;let l1=(x+z+Math.hypot(x-z,2*y))/2,l2=(x+z-Math.hypot(x-z,2*y))/2;return [Math.abs(l1),Math.abs(l2)].sort((a,b)=>b-a)}
function hank(v,k,abs){return [0,1,2].map(i=>abs?v[i*k]+2*v[(i+1)*k]+v[(i+2)*k]:v[i*k]-2*v[(i+1)*k]+v[(i+2)*k])}
function order(v,e,k){const s=sv(hank(v,k,false)),m=sv(hank(e,k,true))[0];return [s.filter(x=>x>m).length,s.filter(x=>x>1e-8).length,s[0],s[1],m]}
function run(){state=0x29ff0291;const cells={},rows=[],mergers=[];let violations=0,wrong=0,oracleWrong=0,mergeViolations=0;
for(let ci=0;ci<cases.length;ci++){const [name,p,b]=cases[ci],truth=p.length;
for(let ai=0;ai<A.length;ai++){const d=A[ai],z=simulate(p,b,d),w=bounds(d);
for(const t of T)if(Math.abs(z[t]-d-q(t,p,b)*d**3)>w[t]+1e-14)violations++;
for(let ni=0;ni<N.length;ni++){const eta=N[ni],key=[ci,ai,ni].join(":"),g=cells[key]={n:reps,truth,cert:[0,0,0,0],oracle:[0,0,0,0],naiveFalse:[0,0,0],certFalse:0,oracleFalse:0};
for(let rep=0;rep<reps;rep++){const v=[0],o=[0],e=[0],oe=[0],obs=[];
for(const t of T){const noiseP=eta*(2*rand()-1),noiseM=eta*(2*rand()-1),plus=z[t]+noiseP,minus=-z[t]+noiseM;obs.push(plus,minus);v[t]=((plus-minus)/2-d)/d**3;o[t]=q(t,p,b)+(noiseP-noiseM)/(2*d**3);e[t]=(eta+w[t])/d**3;oe[t]=eta/d**3;if(Math.abs(v[t]-q(t,p,b))>e[t]+1e-10)violations++}
const f=K.map(k=>order(v,e,k)),h=K.map(k=>order(o,oe,k));
const fc=f.map(x=>x[0]),hc=h.map(x=>x[0]);fc.push(Math.max(...fc));hc.push(Math.max(...hc));
for(let j=0;j<4;j++){if(fc[j]===truth)g.cert[j]++;if(hc[j]===truth)g.oracle[j]++;if(fc[j]>truth){wrong++;g.certFalse++}if(hc[j]>truth){oracleWrong++;g.oracleFalse++}if(j<3&&f[j][1]>truth)g.naiveFalse[j]++}
rows.push([ci,ai,ni,rep,obs,f,h]);
}}}
if(p.length===2){const B=sum(b),center=b[0]*b[1]>0?sum(p.map((r,j)=>r*b[j]))/B:(p[0]+p[1])/2,R=Math.max(...p,center),mom=sum(p.map((r,j)=>b[j]*(r-center))),variance=sum(p.map((r,j)=>Math.abs(b[j])*(r-center)**2)),series=[];
for(let t=1;t<=64;t++){let D=0,H=0;for(let l=1;l<t;l++){D+=l*center**(l-1);if(l>=2)H+=l*(l-1)*R**(l-2)}const full=q(t,p,b),merged=q(t,[center],[B]),base=(a+B)*t,err=Math.abs(full-merged),bound=Math.abs(mom)*D+.5*variance*H;if(err>bound+1e-12)mergeViolations++;series.push([t,full,merged,base,err,bound])}mergers.push({name,p,b,center,B,mom,variance,series})}
}
return {cases,A,N,K,T,reps,cells,rows,mergers,violations,wrong,oracleWrong,mergeViolations,columns:["case","amplitude","noise","rep","signed_measurements","actual_stride_order_naive_sv1_sv2_bound","oracle_stride_order_naive_sv1_sv2_bound"]}}
function plot(s){let o='<svg xmlns="http://www.w3.org/2000/svg" width="950" height="450" viewBox="0 0 950 450"><rect width="950" height="450" fill="white"/><g font-family="Arial" fill="#172b40"><text x="38" y="30" font-size="21" font-weight="bold">Two-pole memory-order certificate</text><text x="38" y="52" font-size="12">Fraction of nonzero two-pole cases attaining rank 2; max over strides 1, 2, 4</text>';for(let ni=0;ni<3;ni++){let x=55+ni*306;o+='<text x="'+(x+110)+'" y="80" text-anchor="middle" font-size="13">Noise '+N[ni]+'</text>';for(let i=0;i<=4;i++){let y=340-i*60;o+='<path d="M'+x+' '+y+' h250" stroke="#ddd"/><text x="'+(x-5)+'" y="'+(y+4)+'" text-anchor="end" font-size="10">'+i*25+'</text>'}for(let j=0;j<4;j++){for(let mode=0;mode<2;mode++){let v=sum([2,3,4,5].map(ci=>s.cells[[ci,j,ni].join(":")][mode?"oracle":"cert"][3]))/128,h=v*240;o+='<rect x="'+(x+14+j*61+mode*20)+'" y="'+(340-h)+'" width="18" height="'+h+'" fill="'+(mode?"#009E73":"#0072B2")+'"/>'}o+='<text x="'+(x+34+j*61)+'" y="358" text-anchor="middle" font-size="11">'+A[j]+'</text>'}}o+='<rect x="55" y="392" width="14" height="14" fill="#0072B2"/><text x="75" y="404" font-size="12">Finite amplitude</text><rect x="240" y="392" width="14" height="14" fill="#009E73"/><text x="260" y="404" font-size="12">Exact cubic oracle, same scaled noise</text><text x="55" y="430" font-size="12">Deterministic constructed cases; abstention does not prove low order.</text></g></svg>';return o}
function plotMerge(s){let o='<svg xmlns="http://www.w3.org/2000/svg" width="900" height="650"><rect width="900" height="650" fill="white"/><g font-family="Arial" fill="#172b40"><text x="40" y="32" font-size="21" font-weight="bold">Pole merging: exact cubic-response errors</text><text x="40" y="52" font-size="12">Solid = merger error; dashed = Taylor bound; dotted = memoryless error</text>';s.mergers.forEach((m,i)=>{let x=60+(i%2)*435,y=285+Math.floor(i/2)*290,max=Math.max(...m.series.flatMap(r=>[r[4],r[5],Math.abs(r[1]-r[3])]),1e-12);o+='<text x="'+x+'" y="'+(y-207)+'" font-size="14">'+m.name+'</text>';for(let j=0;j<=4;j++){let yy=y-j*45;o+='<path d="M'+x+' '+yy+' h360" stroke="#ddd"/><text x="'+(x-6)+'" y="'+(yy+4)+'" font-size="10" text-anchor="end">'+(max*j/4).toPrecision(2)+'</text>'}for(const [color,dash,f] of [['#0072B2','',r=>r[4]],['#D55E00','6 4',r=>r[5]],['#777','2 4',r=>Math.abs(r[1]-r[3])]]){o+='<polyline points="'+m.series.map(r=>[x+(r[0]-1)/63*360,y-f(r)/max*180].join(",")).join(" ")+'" stroke="'+color+'" stroke-dasharray="'+dash+'" stroke-width="2" fill="none"/>'}o+='<text x="'+x+'" y="'+(y+16)+'" font-size="11">1</text><text x="'+(x+360)+'" y="'+(y+16)+'" font-size="11" text-anchor="end">64 updates</text>'});return o+'</g></svg>'}
module.exports={run,plot,plotMerge};
if(typeof require!=="undefined"&&require.main===module){const fs=require("fs"),p=require("path"),s=run();const {rows,...summary}=s;for(const [f,c] of [["results.json",JSON.stringify(summary)],["summary.svg",plot(s)],["merging.svg",plotMerge(s)],...s.cases.map((_,i)=>["trials-"+i+".json",JSON.stringify(rows.filter(r=>r[0]===i))])])fs.writeFileSync(p.join(__dirname,f),c)}
