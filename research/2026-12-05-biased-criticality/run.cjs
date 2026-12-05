'use strict';
function compute(archive){
 const methods=["persistence","historical","common","additive","nonlinear"],sizes=["70m","1.4b","6.9b","12b"],mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
 const f=archive.forecasts;if(f.length!==360)throw Error("unexpected forecast count");
 const key=r=>[r.size,r.step,r.end,r.task].join("|"),base=new Map(f.filter(r=>r.method==="persistence").map(r=>[key(r),r]));
 if(base.size!==72||f.some(r=>!base.has(key(r))||r.y!==base.get(key(r)).y||r.event!==base.get(key(r)).event||r.origin!==base.get(key(r)).origin||!(r.prob>0&&r.prob<1)))throw Error("unpaired data");
 const calibration={};
 for(const m of methods){
  const a=f.filter(r=>r.method===m);if(a.length!==72||new Set(a.map(key)).size!==72)throw Error("duplicate or missing");
  const p=mean(a.map(r=>Number(r.event))),bins=[...new Set(a.map(r=>r.prob))].sort((a,b)=>a-b).map(prob=>{const b=a.filter(r=>r.prob===prob);return {prob,n:b.length,events:b.filter(r=>r.event).length,rate:mean(b.map(r=>Number(r.event)))}});
  const reliability=bins.reduce((s,b)=>s+b.n/a.length*(b.prob-b.rate)**2,0),resolution=bins.reduce((s,b)=>s+b.n/a.length*(b.rate-p)**2,0),uncertainty=p*(1-p),brier=mean(a.map(r=>(r.prob-Number(r.event))**2)),log=mean(a.map(r=>-Math.log(r.event?r.prob:1-r.prob))),mse=mean(a.map(r=>(r.p-r.y)**2));
  if(Math.abs(brier-(uncertainty-resolution+reliability))>1e-12||Math.abs(brier-archive.overall[m].brier)>1e-12||Math.abs(log-archive.overall[m].log)>1e-12||Math.abs(mse-archive.overall[m].mse)>1e-12)throw Error("score verification failed");
  calibration[m]={n:a.length,events:a.filter(r=>r.event).length,meanProbability:mean(a.map(r=>r.prob)),eventRate:p,reliability,resolution,uncertainty,brier,log,mse,bins};
 }
 const contrasts={};for(const m of methods.filter(m=>m!=="nonlinear")){
  contrasts[m]={};for(const metric of ["mse","log","brier"]){
   const loss=r=>metric==="mse"?(r.p-r.y)**2:metric==="log"?-Math.log(r.event?r.prob:1-r.prob):(r.prob-Number(r.event))**2;
   const values=sizes.map(size=>mean(f.filter(r=>r.method===m&&r.size===size).map(loss))-mean(f.filter(r=>r.method==="nonlinear"&&r.size===size).map(loss)));
   const signs=values.filter(v=>v!==0),n=signs.length,k=signs.filter(v=>v>0).length;let extreme=0;for(let i=0;i<2**n;i++){let c=0;for(let j=0;j<n;j++)c+=(i>>j)&1;if(Math.abs(2*c-n)>=Math.abs(2*k-n))extreme++}
   contrasts[m][metric]={values,positive:k,negative:n-k,hypotheticalSignP:extreme/2**n};
  }
 }
 const folds=[],scaling=[],grid=[],trajectory=[],d=.2,boundC=2/(3*Math.sqrt(3));
 for(const lambda of [.9,1,1.01,1.05,1.1,1.2,1.4])if(lambda>1){
  const zc=Math.sqrt(1-1/lambda),hc=lambda*zc-Math.atanh(zc),residual=Math.abs(Math.tanh(lambda*zc-hc)-zc),slope=lambda*(1-zc*zc);
  if(residual>1e-13||Math.abs(slope-1)>1e-13)throw Error("fold check");
  folds.push({lambda,zc,hc,asymptotic:2/3*(lambda-1)**1.5,ratio:hc/(2/3*(lambda-1)**1.5),residual,slope});
 }
 for(let i=1;i<=6;i++){
  const h=10**(-i);let lo=0,hi=1;for(let j=0;j<100;j++){const mid=(lo+hi)/2;if(Math.tanh(mid+h)>mid)lo=mid;else hi=mid;}
  const z=(lo+hi)/2,residual=Math.abs(Math.tanh(z+h)-z),gap=z*z;
  if(residual>1e-13)throw Error("root");
  scaling.push({h,z,gap,amplitudeRatio:z/Math.cbrt(3*h),gapRatio:gap/(3*h)**(2/3),relaxation:-1/Math.log1p(-gap),residual});
 }
 for(const lambda of [.9,1,1.2,1.4])for(const h of [-.1,0,.1])for(const m of [-.7,-.2,0,.2,.7])for(const q of [-.3,-.1,0,.1,.3]){
  const u=Math.tanh(lambda*m+h+d*q),v=Math.tanh(lambda*m+h-d*q),nextM=(u+v)/2,nextQ=(u-v)/2,defect=Math.abs(nextM-Math.tanh(lambda*m+h)),bound=boundC*d*d*q*q;
  if(defect>bound+1e-14||Math.abs(nextQ)>Math.abs(d*q)+1e-14)throw Error("projection bound");
  grid.push({lambda,h,m,q,defect,bound,nextQ});
 }
 let m=.02,q=.8,z=m,errBound=0;const lambda=1.2,h=.005;
 for(let t=0;t<=30;t++){trajectory.push({t,m,q,z,error:Math.abs(m-z),bound:errBound});if(Math.abs(m-z)>errBound+1e-12)throw Error("trajectory bound");const u=Math.tanh(lambda*m+h+d*q),v=Math.tanh(lambda*m+h-d*q);errBound=lambda*errBound+boundC*d*d*q*q;m=(u+v)/2;q=(u-v)/2;z=Math.tanh(lambda*z+h);}
 return {source:"e6cb2a399671e63ca4704cb327e650e289a7679c",calibration,contrasts,folds,scaling,grid,trajectory};
}
function plot(r){
 const s=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="390" viewBox="0 0 1080 390"><rect width="1080" height="390" fill="white"/><g font-family="Arial,sans-serif" font-size="12" fill="#222">'];
 const line=(x1,y1,x2,y2,style='stroke="#888"')=>s.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${style}/>`);
 const txt=(x,y,t,extra='')=>s.push(`<text x="${x}" y="${y}" ${extra}>${t}</text>`);
 const path=(points,color)=>s.push(`<polyline points="${points.map(p=>p.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="2.5"/>`);
 txt(20,24,'A. Exact fold boundary','font-size="16" font-weight="bold"');const X=l=>55+(l-1)/.4*270,Y=h=>174-h/.16*130;
 for(const h of [-.15,-.1,-.05,0,.05,.1,.15]){line(55,Y(h),325,Y(h),'stroke="#ddd"');txt(48,Y(h)+4,h.toFixed(2),'text-anchor="end"');}
 for(const l of [1,1.1,1.2,1.3,1.4])txt(X(l),320,l.toFixed(1),'text-anchor="middle"');
 const curve=Array.from({length:101},(_,i)=>{const l=1+.4*i/100,z=Math.sqrt(1-1/l),h=l*z-Math.atanh(z);return [X(l),h]});
 path(curve.map(([x,h])=>[x,Y(h)]),'#0072B2');path(curve.map(([x,h])=>[x,Y(-h)]),'#0072B2');txt(190,344,'Collective eigenvalue λ','text-anchor="middle"');txt(10,42,'Bias h');txt(207,172,'3 equilibria','text-anchor="middle"');txt(190,90,'1 equilibrium','text-anchor="middle"');
 txt(370,24,'B. Bias rounding at λ = 1','font-size="16" font-weight="bold"');const X2=h=>405+(-Math.log10(h)-1)/5*270,Y2=y=>305-(y-.6)/.42*260;
 for(const v of [.6,.7,.8,.9,1]){line(405,Y2(v),675,Y2(v),'stroke="#ddd"');txt(399,Y2(v)+4,v.toFixed(1),'text-anchor="end"');}
 for(let i=1;i<=6;i++)txt(X2(10**(-i)),320,'10^−'+i,'text-anchor="middle"');
 path(r.scaling.map(z=>[X2(z.h),Y2(z.amplitudeRatio)]),'#0072B2');path(r.scaling.map(z=>[X2(z.h),Y2(z.gapRatio)]),'#D55E00');txt(540,344,'Common bias h','text-anchor="middle"');txt(420,65,'Amplitude / (3h)^(1/3)','fill="#0072B2"');txt(420,82,'Gap / (3h)^(2/3)','fill="#D55E00"');
 txt(720,24,'C. Frozen Pythia Brier decomposition','font-size="16" font-weight="bold"');const X3=v=>830+v/.35*218;
 for(const v of [0,.1,.2,.3]){line(X3(v),43,X3(v),305,'stroke="#ddd"');txt(X3(v),320,v.toFixed(1),'text-anchor="middle"');}
 Object.entries(r.calibration).forEach(([m,v],i)=>{const y=56+i*49;txt(720,y+12,m);s.push(`<rect x="830" y="${y}" width="${X3(v.reliability)-830}" height="13" fill="#D55E00"/><rect x="830" y="${y+15}" width="${X3(v.resolution)-830}" height="13" fill="#0072B2"/>`);});
 txt(830,344,'Reliability error','fill="#D55E00"');txt(960,344,'Resolution','fill="#0072B2"');txt(20,376,'Synthetic theory (A,B); retrospective calibration of 72 held-out targets per method (C). Not an LLM bifurcation.');return s.join('\n')+'\n</g></svg>\n';
}
module.exports={compute,plot};
if(require.main===module){const fs=require('node:fs'),path=require('node:path');const archive=JSON.parse(fs.readFileSync(path.join(__dirname,'../2026-12-05-unseen-size-switching/results.json'),'utf8'));const r=compute(archive);fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(r,null,2)+'\n');fs.writeFileSync(path.join(__dirname,'results.svg'),plot(r));}
