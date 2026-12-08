function experiment(){
const cases=[
["clustered positive",[.2,.22,.25,.5,.53,.85,.86,.89],Array(8).fill(.03)],
["diffuse positive",[.1,.2,.35,.45,.6,.7,.85,.95],Array(8).fill(.03)],
["alternating signed",[.2,.22,.5,.52,.8,.82,.93,.95],[.03,-.03,.03,-.03,.03,-.03,.03,-.03]],
["slow signed",[.6,.62,.75,.77,.9,.92,.97,.98],[.03,.03,-.03,-.03,.03,.03,-.03,-.03]]];
const sum=a=>a.reduce((x,y)=>x+y,0), a=-.02, H=64, N=512, R=.5;
function cluster(p){const b=sum(p.map(v=>v[1])),r=sum(p.map(v=>v[0]*v[1]))/b,hi=Math.max(r,...p.map(v=>v[0]));return {p,b,r,cost:2*sum(p.map(v=>Math.abs(v[1])*(v[0]-r)**2))/(1-hi)**2};}
function groups(p){return [p.filter(v=>v[1]>0),p.filter(v=>v[1]<0)].filter(v=>v.length);}
function partitions(p,k){if(k===1)return [[cluster(p)]];let out=[];for(let j=1;j<=p.length-k+1;j++)for(const rest of partitions(p.slice(j),k-1))out.push([cluster(p.slice(0,j)),...rest]);return out;}
function candidates(gs,k){if(gs.length===1)return partitions(gs[0],k);let out=[];for(let j=1;j<=gs[0].length;j++)if(k-j>=1&&k-j<=gs[1].length)for(const p of partitions(gs[0],j))for(const q of partitions(gs[1],k-j))out.push([...p,...q]);return out;}
function cost(c){return sum(c.map(v=>v.cost));}
function greedy(gs,k){let cc=gs.map(g=>g.map(v=>[v]));while(sum(cc.map(g=>g.length))>k){let best=[Infinity,0,0];cc.forEach((g,i)=>{for(let j=0;j<g.length-1;j++){let gap=g[j+1][0][0]-g[j][g[j].length-1][0];if(gap<best[0])best=[gap,i,j];}});let [,i,j]=best;cc[i].splice(j,2,[...cc[i][j],...cc[i][j+1]]);}return cc.flat().map(cluster);}
function kernel(p,l){return sum(p.map(([r,b])=>b*(1-r)*r**l));}
function advance(p,y,u){return p.map(([r],i)=>r*y[i]+(1-r)*u);}
function read(p,y){return sum(p.map((v,i)=>v[1]*y[i]));}
let seed=472381;function random(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;}
let inputs=[];for(let j=0;j<16;j++){inputs.push(Array.from({length:H},()=>random()));let block=Array.from({length:8},()=>random()<.5?0:1);inputs.push(Array.from({length:H},(_,t)=>block[Math.floor(t/8)]));inputs.push(Array.from({length:H},(_,t)=>(t+j)%2));}
function auto(p,q,cert,x0,aa=a){let x=x0,z=x0,y=p.map(()=>0),w=q.map(()=>0),e=0,emax=0,guard=true,valid=0,viol=0,maxErr=0,lastBound=0,err=[];const absB=sum(p.map(v=>Math.abs(v[1]))),L=1+(absB+3*Math.abs(a))*R*R;
for(let t=0;t<H;t++){let nx=x+x*(1-x*x)*(a*x*x+read(p,y)),nz=z+z*(1-z*z)*(aa*z*z+read(q,w));y=advance(p,y,x*x);w=advance(q,w,z*z);
if(guard&&cert!==null&&Math.abs(z)+e<=R){let ne=L*e+R*(R*R*cert+2*R*absB*emax);emax=Math.max(emax,e);e=ne;lastBound=e;valid++;if(Math.abs(nx-nz)>e+1e-10)viol++;}else guard=false;
x=nx;z=nz;let er=Math.abs(x-z);maxErr=Math.max(maxErr,er);err.push(er);}
return {x0,valid,viol,maxErr,endErr:err.at(-1),lastBound};}
let rows=[],memless=[],viol=0,checks=0;
for(const [name,poles,weights] of cases){let p=poles.map((r,i)=>[r,weights[i]]),gs=groups(p),B=sum(weights);
memless.push({name,c:a+B,runs:[.05,.15,.30].map(x=>auto(p,[],null,x,a+B))});
for(const k of [2,4,6,8]){let opts=candidates(gs,k),best=opts.reduce((x,y)=>cost(y)<cost(x)?y:x);for(const [method,c] of [["optimal",best],["greedy",greedy(gs,k)]]){
let q=c.map(v=>[v.r,v.b]),cert=cost(c),d=Array.from({length:N},(_,l)=>kernel(p,l)-kernel(q,l)),pos=sum(d.map(v=>Math.max(0,v))),neg=sum(d.map(v=>Math.max(0,-v))),lower=Math.max(pos,neg),tail=sum([...p,...q].map(([r,b])=>Math.abs(b)*r**N)),upper=lower+tail;
let adv=[1,-1].map(s=>Array.from({length:H},(_,t)=>s*d[H-1-t]>0?1:0)),maxForced=0,advErrors=[];
for(const [i,u] of [...inputs,...adv].entries()){let y=p.map(()=>0),w=q.map(()=>0),max=0;for(const v of u){y=advance(p,y,v);w=advance(q,w,v);let er=Math.abs(read(p,y)-read(q,w));max=Math.max(max,er);checks++;if(er>cert+1e-10)viol++;}maxForced=Math.max(maxForced,max);if(i>=inputs.length)advErrors.push(Math.abs(read(p,y)-read(q,w)));}
let runs=[.05,.15,.30].map(x=>auto(p,q,cert,x));rows.push({name,k,method,clusters:c.map(v=>({p:v.p,b:v.b,r:v.r,cost:v.cost})),partitions:opts.length,cubic:a+B,cert,lower,upper,maxForced,advErrors,runs});}}
}
return {cases,rows,memless,forcedChecks:checks,forcedViolations:viol,autoChecks:sum(rows.flatMap(r=>r.runs.map(v=>v.valid))),autoViolations:sum(rows.flatMap(r=>r.runs.map(v=>v.viol)))};
}
module.exports=experiment;
if(require.main===module) process.stdout.write(JSON.stringify(experiment(),null,2)+"\n");
