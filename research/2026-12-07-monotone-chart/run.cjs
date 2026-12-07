const pairs=[[0,0],[1,0],[0,1],[2,0],[1,1],[0,2],[3,0],[2,1],[1,2],[0,3]];
const add=(a,b)=>[a[0]+b[0],a[1]+b[1]],sub=(a,b)=>[a[0]-b[0],a[1]-b[1]],mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]],scale=(a,s)=>[a[0]*s,a[1]*s],abs=a=>Math.hypot(...a),conj=a=>[a[0],-a[1]],I=[0,1],cis=a=>[Math.cos(a),Math.sin(a)];
function norm2(a,b){const t=abs(a)**2+abs(b)**2,d=a[0]*b[1]-a[1]*b[0];return Math.sqrt((t+Math.sqrt(Math.max(0,t*t-4*d*d)))/2)}
function evalH(H,z){const p=[[1,0],z,mul(z,z),mul(mul(z,z),z)],q=p.map(conj);return H.reduce((a,c,i)=>add(a,mul(c,mul(p[pairs[i][0]],q[pairs[i][1]]))),[0,0]);}
function evalF(F,z){return F.map(c=>c.reduce((a,b,k)=>a+b*z[0]**pairs[k][0]*z[1]**pairs[k][1],0));}
const horner=(c,r)=>c.reduceRight((a,b)=>a*r+b,0);
function angular(H,N=256){const out={norm:[0,0,0],mono:[0,0,0],coarse:[0,0,0]};
for(let d=2;d<=3;d++){let lip=0,coarse=0,maxN=0,maxM=0;
for(let k=3;k<pairs.length;k++){const [j,l]=pairs[k];if(j+l!==d)continue;coarse+=d*abs(H[k]);lip+=abs(H[k])*(j*Math.abs(j-l-1)+l*Math.abs(j-l+1));}
for(let i=0;i<N;i++){let A=[0,0],B=[0,0],theta=2*Math.PI*i/N;
for(let k=3;k<pairs.length;k++){const [j,l]=pairs[k];if(j+l!==d)continue;if(j)A=add(A,scale(mul(H[k],cis((j-l-1)*theta)),j));if(l)B=add(B,scale(mul(H[k],cis((j-l+1)*theta)),l));}
maxN=Math.max(maxN,abs(A)+abs(B));maxM=Math.max(maxM,abs(B)-A[0]);}
out.norm[d-1]=Math.min(coarse,maxN+lip*Math.PI/N);out.mono[d-1]=Math.min(out.norm[d-1],maxM+lip*Math.PI/N);out.coarse[d-1]=coarse;}
return out;}
function run(sparse,dense,previous){const rows=[],groups=[],details=[],T=200,m=.01,grid=[.005,.01,.015,.02,.025,.03,.035,.04,.045,.05,.06,.075,.1],methods=["coarse","norm","mono"],counts={};for(const k of methods)counts[k]={full:0,valid:0,violations:0,maxExcess:0,halfViolations:0,halfChecks:0};
for(const name of ["teacher","learned"])for(const offset of [0,.000025,.0001,.0004]){
const n=offset?sparse.models[name].families.find(x=>x.offset===offset).n:sparse.models[name].critical;
const F=(offset?dense.models[name].families.find(x=>x.offset===offset):dense.models[name].critical).corrected;
const info=previous.chartInfo.find(x=>x.name===name&&x.offset===offset),d=info.d,l=abs(n.lam),ang=angular(n.H),q=r=>horner(ang.norm,r);
const charts=Object.fromEntries(methods.map(k=>[k,grid.map(R=>{const a=horner(ang[k],R),s=R*R,K=norm2(add(n.lam,scale(n.g,3*s)),mul(I,add(n.lam,scale(n.g,s))));return {R,a,chord:Math.max(0,(K-l)/s),high:d.slice(4).reduce((a,v,i)=>a+v*R**i,0),floor:horner(d.slice(0,4),R)};}).filter(c=>c.a<1)]));
details.push({name,offset,ang,chartMax:Object.fromEntries(methods.map(k=>[k,charts[k].at(-1)?.R||0]))});
for(const R of [.005,.01,.025,.05]){
const schedule={};for(const k of methods){let b=0,r=R;const values=[];for(let t=1;t<=T;t++){let nr=r*abs(add(n.lam,scale(n.g,r*r))),best=Infinity;for(const c of charts[k]){const rad=r+b;if(rad>c.R)continue;const rad2=rad*rad,next=(l+c.chord*rad2)*b+(c.floor+c.high*rad2*rad2)/(1-c.a);if(nr+next<=c.R&&next<best)best=next;}
if(!Number.isFinite(best))break;b=best;const bound=(1+(k==="coarse"?horner(ang.coarse,nr+b):q(nr+b)))*b;if(bound>m)break;values.push(bound);r=nr;}schedule[k]=values;}
groups.push({name,offset,R,horizon:Object.fromEntries(methods.map(k=>[k,schedule[k].length])),last:Object.fromEntries(methods.map(k=>[k,schedule[k].at(-1)||null])),schedule});
for(const frac of [1,.5])for(let p=0;p<16;p++){const phase=p*2*Math.PI/16;let z=scale(cis(phase),R*frac),x=evalH(n.H,z),maxError=0;
for(let t=1;t<=T;t++){x=evalF(F,x);z=mul(add(n.lam,scale(n.g,abs(z)**2)),z);const e=abs(sub(x,evalH(n.H,z)));maxError=Math.max(maxError,e);for(const k of methods)if(t<=schedule[k].length){const excess=e-schedule[k][t-1],c=counts[k];if(frac===1){c.valid++;c.maxExcess=Math.max(c.maxExcess,excess);if(excess>1e-12)c.violations++;}else{c.halfChecks++;if(excess>1e-12)c.halfViolations++;}}}
if(frac===1)for(const k of methods)if(schedule[k].length===T)counts[k].full++;rows.push({name,offset,R,frac,phase,maxError});}
}}
return {parent:"96abf8e7831a0a060ff819f9b7d390f385b2acd0",T,m,counts,details,groups,rows};}
function plot(j){let s='<svg xmlns="http://www.w3.org/2000/svg" width="760" height="420" viewBox="0 0 760 420"><rect width="760" height="420" fill="white"/><g font-family="sans-serif" fill="#222"><text x="32" y="30" font-size="20" font-weight="bold">Offline boundary-radius certificates</text><text x="32" y="52" font-size="13">Teacher critical map, valid horizon (cap 200); all phases</text>';const g=j.groups.filter(x=>x.name==="teacher"&&x.offset===0),ks=["coarse","norm","mono"],cols=["#999999","#0072b2","#009e73"];for(let t=0;t<=200;t+=50){let y=340-t*1.3;s+='<path d="M60 '+y+' H740" stroke="#ddd"/><text x="50" y="'+(y+4)+'" font-size="12" text-anchor="end">'+t+'</text>'}g.forEach((r,i)=>{let x=140+170*i;ks.forEach((k,m)=>{let h=r.horizon[k]*1.3;s+='<rect x="'+(x-46+m*32)+'" y="'+(340-h)+'" width="28" height="'+h+'" fill="'+cols[m]+'"/><text x="'+(x-32+m*32)+'" y="'+(335-h)+'" font-size="11" text-anchor="middle">'+r.horizon[k]+'</text>'});s+='<text x="'+x+'" y="361" font-size="12" text-anchor="middle">R='+r.R+'</text>'});ks.forEach((k,i)=>s+='<rect x="'+(40+230*i)+'" y="389" width="12" height="12" fill="'+cols[i]+'"/><text x="'+(58+230*i)+'" y="400" font-size="12">'+["Coefficient norm","Angular norm","Strong monotonicity"][i]+'</text>');return s+'</g></svg>\n';}
if(typeof module!=="undefined")module.exports={run,plot};if(typeof require!=="undefined"&&require.main===module){const fs=require("node:fs"),p=require("node:path"),read=x=>JSON.parse(fs.readFileSync(p.join(__dirname,x),"utf8"));const j=run(read("../2026-12-07-sparse-normal-form/results.json"),read("../2026-12-07-compiled-center/results.json"),read("../2026-12-07-latent-certificate/results.json"));fs.writeFileSync(p.join(__dirname,"results.json"),JSON.stringify(j,null,2)+"\n");fs.writeFileSync(p.join(__dirname,"summary.svg"),plot(j));}
