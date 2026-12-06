// Run: node run.cjs INPUT.json PRIOR_RESULTS.json OUTDIR
function calculate(input,archive){
 const counts=new Map();
 for(const f of input.inputs) for(const line of f.csv.trim().split(/\r?\n/).slice(1)){
  const [seed,step,ct,et,task,acc,correct,total]=line.split(",");
  const key=[f.name,seed,step,task].join(":");
  if(counts.has(key)||Math.abs(+acc-(+correct/+total))>1e-12)throw Error("count mismatch "+key);
  counts.set(key,{c:+correct,n:+total});
 }
 const logistic=x=>1/(1+Math.exp(-x)),logit=p=>Math.log(p/(1-p));
 const synthetic=[];
 for(const e of [0,.1,.2,.3,.4,.5])for(const c of [0,.1,.2,.3,.4,.5])for(const h of [.01,.05,.1,.2])for(const b of [0,.4]){
  function g(s,t){const x=s+e*t+c*s*t;return 4*(.6*x+b*x*t)}
  const points=[[h,h],[h,-h],[-h,h],[-h,-h]].map(([s,t])=>logistic(g(s,t)));
  const mixed=a=>(a[0]-a[1]-a[2]+a[3])/(4*h*h);
  const raw=mixed(points),rawLogit=mixed(points.map(logit)),corrected=rawLogit-2.4*c;
  if(Math.abs(corrected-4*b)>1e-10)throw Error("correction failed");
  synthetic.push({e,c,h,b,raw,rawLogit,corrected,physical:4*b,rawError:rawLogit-4*b});
 }
 const records=archive.records.map(row=>{
  const name=row.cell.split(":")[0];
  const a=counts.get([name,row.seed,2,row.task].join(":")),z=counts.get([name,row.seed,3,row.task].join(":"));
  if(!a||!z||a.n!==z.n||Math.abs(a.c/a.n-row.x)>1e-12||Math.abs(z.c/z.n-row.y)>1e-12)throw Error("archive mismatch");
  return {...row,n:z.n,origin:a.c,destination:z.c,exactEvent:20*Math.abs(z.c-a.c)>=z.n,floatEvent:Math.abs(row.y-row.x)>=.05};
 });
 if(records.length!==54||counts.size!==216)throw Error("coverage");
 const names=["persistence","historical","null","additive"],loss=(p,v)=>-Math.log(v?p:1-p);
 const sensitivity=[];
 for(let k=0;k<=5;k++)for(let m=0;m<4;m++){
  const sums={mseLo:0,mseHi:0,eventLo:0,eventHi:0,pointMse:0,pointEvent:0,ambiguous:0};
  for(const r of records){
   let mse=[],event=[],labels=new Set();
   for(let y=Math.max(0,r.destination-k);y<=Math.min(r.n,r.destination+k);y++){
    const a=y/r.n,ev=20*Math.abs(y-r.origin)>=r.n;
    labels.add(ev);mse.push((a-r.p[m])**2-(a-r.p[4])**2);
    event.push(loss(r.pr[m],ev)-loss(r.pr[4],ev));
   }
   sums.mseLo+=Math.min(...mse);sums.mseHi+=Math.max(...mse);
   sums.eventLo+=Math.min(...event);sums.eventHi+=Math.max(...event);
   sums.pointMse+=(r.y-r.p[m])**2-(r.y-r.p[4])**2;
   sums.pointEvent+=loss(r.pr[m],r.exactEvent)-loss(r.pr[4],r.exactEvent);
   sums.ambiguous+=+(labels.size>1);
  }
  for(const key of Object.keys(sums))if(key!=="ambiguous")sums[key]/=records.length;
  sensitivity.push({k,baseline:names[m],...sums});
 }
 return {synthetic,records,sensitivity,countRows:counts.size,exactEvents:records.filter(r=>r.exactEvent).length,floatEvents:records.filter(r=>r.floatEvent).length,boundaryDiscrepancies:records.filter(r=>r.exactEvent!==r.floatEvent),maxCorrectionError:Math.max(...synthetic.map(r=>Math.abs(r.corrected-r.physical)))};
}
function plot(j){
 const W=920,H=660,esc=x=>String(x).replace(/&/g,"&amp;").replace(/</g,"&lt;");
 let s=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#17212b"><text x="30" y="30" font-size="22" font-weight="bold">Intervention fidelity and forecast sensitivity</text>`;
 const txt=(x,y,t,sz=12)=>`<text x="${x}" y="${y}" font-size="${sz}">${esc(t)}</text>`;
 const line=(x,y,X,Y,c="#9ca3af",w=1)=>`<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${c}" stroke-width="${w}"/>`;
 const colors=["#0072b2","#d55e00"];
 for(const [idx,key] of ["mse","event"].entries()){
  const x0=85+idx*445,y0=90,ww=345,hh=240;
  const d=j.sensitivity.filter(r=>["null","additive"].includes(r.baseline)),scale=idx===0?1000:1;
  const vals=d.flatMap(r=>[r[key+"Lo"]*scale,r[key+"Hi"]*scale,0]),lo=Math.min(...vals),hi=Math.max(...vals);
  const X=k=>x0+k/5*ww,Y=v=>y0+hh-(v-lo)/(hi-lo)*hh;
  s+=txt(x0-45,y0-17,idx===0?"A. MSE improvement × 1000":"B. Event log-loss improvement",15);
  for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4;s+=line(x0,Y(v),x0+ww,Y(v),"#e4e7eb")+txt(x0-53,Y(v)+4,v.toFixed(idx===0?3:4),10)}
  s+=line(x0,Y(0),x0+ww,Y(0),"#111827",1.4);
  for(let k=0;k<=5;k++)s+=txt(X(k)-4,y0+hh+18,k);
  for(const [i,b] of ["null","additive"].entries()){
   for(const r of d.filter(q=>q.baseline===b)){
    const x=X(r.k)+(i?5:-5),a=Y(r[key+"Lo"]*scale),z=Y(r[key+"Hi"]*scale);
    s+=line(x,a,x,z,colors[i],3)+line(x-4,a,x+4,a,colors[i],2)+line(x-4,z,x+4,z,colors[i],2);
   }
  }
  s+=txt(x0+15,y0+hh+42,"Maximum changed destination items per target");
 }
 s+=line(85,400,110,400,colors[0],3)+txt(118,404,"versus common-driver null")+line(360,400,385,400,colors[1],3)+txt(393,404,"versus additive");
 s+=txt(40,455,"C. False nonlinear interaction from imperfect intervention coordinates",15);
 const x0=90,y0=485,w=700,h=110,X=c=>x0+c/.5*w,Y=v=>y0+h-v/1.25*h;
 s+=line(x0,y0+h,x0+w,y0+h)+line(x0,y0,x0,y0+h);
 for(const c of [0,.1,.2,.3,.4,.5]){
  const r=j.synthetic.find(r=>r.e===.2&&r.c===c&&r.h===.1&&r.b===0);
  s+=`<circle cx="${X(c)}" cy="${Y(r.rawLogit)}" r="4" fill="${colors[1]}"/><circle cx="${X(c)}" cy="${Y(r.corrected)}" r="4" fill="${colors[0]}"/>`+txt(X(c)-5,y0+h+18,c);
 }
 s+=txt(100,640,"Intervention curvature c  |  orange: uncorrected logit contrast; blue: corrected contrast");
 s+=`</g></svg>\n`;return s;
}
module.exports={calculate,plot};
if(require.main===module){const fs=require("node:fs"),p=require("node:path");const [a,b,d]=process.argv.slice(2);if(!d)throw Error("need input, prior results, outdir");const j=calculate(JSON.parse(fs.readFileSync(a,"utf8")),JSON.parse(fs.readFileSync(b,"utf8")));fs.mkdirSync(d,{recursive:true});fs.writeFileSync(p.join(d,"results.json"),JSON.stringify(j,null,2)+"\n");fs.writeFileSync(p.join(d,"results.svg"),plot(j));}
