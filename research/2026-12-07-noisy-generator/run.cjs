function run(){
const I=[1,0,0,1], M=7, N=64, delays=[.002,.02,.05,.08,.12,1], noises=[.0001,.001,.01];
const cases=[["diagonal",[-.2,0,0,-.4]],["alias-rotation",[-.2,-2*Math.PI,2*Math.PI,-.2]],["nonnormal",[-.2,4,0,-.4]],["unstable-rotation",[.2,-2,2,.2]],["near-critical",[.002,-2,2,.002]],["weak-stable",[-.002,0,0,-.003]]];
const add=(a,b)=>a.map((x,i)=>x+b[i]), sub=(a,b)=>a.map((x,i)=>x-b[i]), scale=(a,s)=>a.map(x=>x*s), mul=(a,b)=>[a[0]*b[0]+a[1]*b[2],a[0]*b[1]+a[1]*b[3],a[2]*b[0]+a[3]*b[2],a[2]*b[1]+a[3]*b[3]], norm=a=>Math.max(Math.abs(a[0])+Math.abs(a[1]),Math.abs(a[2])+Math.abs(a[3]));
function exp(a){let p=I,s=I;for(let i=1;i<=80;i++){p=scale(mul(p,a),1/i);s=add(s,p)}return s}
function log(a){let x=sub(a,I),p=I,s=[0,0,0,0];for(let i=1;i<=N;i++){p=mul(p,x);s=add(s,scale(p,(i%2?1:-1)/i))}return s}
let seed=271828183;function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
function classify(j,e){let [a,b,c,d]=j, tr=a+d,det=a*d-b*c,dt=j.reduce((s,v)=>s+Math.abs(v),0)*e+2*e*e;return tr+2*e<0&&det-dt>0?"stable":tr-2*e>0||det+dt<0?"unstable":"abstain"}
function edge(j,e){return j[1]>e?1:j[1]<-e?-1:0}
let records=[],summary=[],violations=0,wrong=0,checks=0;
for(const [name,j] of cases)for(const t of delays)for(const eta of noises){
if(norm(j)>M)throw Error("prior violated");
const exact=exp(scale(j,t)), truth=classify(j,0), truthEdge=Math.sign(j[1]), closure=Math.abs(j[1]);
for(let rep=0;rep<32;rep++){
const noise=I.map(()=>eta*(rand()-.5)), a=add(exact,noise), q=Math.expm1(t*M), obs=norm(sub(a,I));
const fd=scale(sub(a,I),1/t), fb=(q-t*M+eta)/t;
const defect=Math.abs(a[0]-Math.exp(t*j[0]))+Math.abs(a[1]), low=Math.max(0,defect-eta)/(t*Math.exp(t*M)), up=q<1?(defect+eta)/(t*(1-q)):null;
const logValid=q<1&&obs<1;
const rr=Math.max(obs,Math.min(q,obs+eta));
let methods={forward:{estimate:fd,bound:fb}};
if(logValid&&rr<1){const tail=obs**(N+1)/((N+1)*(1-obs));methods.log={estimate:scale(log(a),1/t),bound:(eta/(1-rr)+tail)/t}}
for(const m of Object.values(methods)){m.error=norm(sub(m.estimate,j));m.stability=classify(m.estimate,m.bound);m.edge=edge(m.estimate,m.bound);checks++;if(m.error>m.bound+1e-10)violations++;if(m.stability!=="abstain"&&m.stability!==truth)wrong++;if(m.edge!==0&&m.edge!==truthEdge)wrong++}
checks++;if(low>closure+1e-10)violations++;if(up!==null){checks++;if(up<closure-1e-10)violations++}
records.push({name,t,eta,rep,truth,truthEdge,closure,observation:a,defect,low,up,methods})
}}
for(const t of delays)for(const eta of noises)for(const method of ["forward","log"]){let group=records.filter(r=>r.t===t&&r.eta===eta), v=group.filter(r=>r.methods[method]).map(r=>r.methods[method]);summary.push({t,eta,method,n:group.length,valid:v.length,stability:v.filter(m=>m.stability!=="abstain").length,edge:v.filter(m=>m.edge!==0).length,meanError:v.length?v.reduce((s,m)=>s+m.error,0)/v.length:null,meanBound:v.length?v.reduce((s,m)=>s+m.bound,0)/v.length:null})}
return {M,N,delays,noises,cases,checks,violations,wrong,summary,records}
}
function plot(result){
const rows=result.summary.filter(r=>r.eta===.001), W=780,H=390, x=i=>100+i*108, y=v=>302-240*v/192;
let s='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#17263a"><text x="390" y="25" text-anchor="middle" font-size="19" font-weight="bold">Certified stability classifications at noise bound 0.001</text>';
for(const v of [0,48,96,144,192])s+='<line x1="56" x2="748" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#d9dee4"/><text x="49" y="'+(y(v)+4)+'" font-size="12" text-anchor="end">'+v+'</text>';
result.delays.forEach((t,i)=>{for(const [k,m,c] of [[0,"forward","#718096"],[1,"log","#0072b2"]]){let a=rows.find(r=>r.t===t&&r.method===m);let X=x(i)+k*27;s+='<rect x="'+X+'" y="'+y(a.stability)+'" width="24" height="'+(302-y(a.stability))+'" fill="'+c+'"/><text x="'+(X+12)+'" y="'+(y(a.stability)-5)+'" font-size="11" text-anchor="middle">'+a.stability+'</text>'}s+='<text x="'+(x(i)+25)+'" y="322" font-size="12" text-anchor="middle">'+t+'</text>'});
s+='<text x="390" y="345" text-anchor="middle" font-size="13">Observation delay (time units); 192 cases per delay</text><rect x="230" y="360" width="14" height="14" fill="#718096"/><text x="250" y="372" font-size="12">Forward difference</text><rect x="390" y="360" width="14" height="14" fill="#0072b2"/><text x="410" y="372" font-size="12">Matrix log (short-delay guard)</text></g></svg>';return s
}
if(typeof module!=="undefined")module.exports={run,plot};
if(typeof require!=="undefined"&&require.main===module){const fs=require("fs"),path=require("path"),r=run();const {records,...summary}=r;fs.writeFileSync(path.join(__dirname,"results.json"),JSON.stringify(summary));for(const [name] of r.cases)fs.writeFileSync(path.join(__dirname,"records-"+name+".json"),JSON.stringify(records.filter(v=>v.name===name)));fs.writeFileSync(path.join(__dirname,"summary.svg"),plot(r));}
