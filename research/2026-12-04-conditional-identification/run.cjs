// Conditional identification audit. Node 18+: node run.cjs input.json outdir
function run(input){
const seeds=[123,33,42], tasks=['fomc','scienceqa','numgluecm'], names=['persistence','historical','null','additive','interaction'];
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length, dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), clip=x=>Math.max(0,Math.min(1,x));
const norm=a=>Math.sqrt(dot(a,a));
function parse(raw){
 let D=[];
 for(const f of raw.inputs){
  let states={};for(const line of f.csv.trim().split(/\r?\n/).slice(1)){
   let [s,t,_,__,task,acc,c,n]=line.split(',');s=+s;t=+t;let j=tasks.indexOf(task);if(j<0||Math.abs(+acc-c/n)>1e-10)throw Error('input mismatch');
   (states[s+':'+t]??=[])[j]=c/n;
  }
  for(const s of seeds)for(let t=1;t<=3;t++){let x=states[s+':'+(t-1)],y=states[s+':'+t];if(x.length!==3||y.length!==3)throw Error('missing'); D.push({s,t,cell:f.name+':'+t,x,y});}
 }return D;
}
function phi(x,j){let v=x[j],o=[v,v*v,v*v*v];for(let i=0;i<3;i++)if(i!==j)o.push(x[i],x[i]*x[i]);for(let i=0;i<3;i++)for(let l=i+1;l<3;l++)o.push(x[i]*x[l]);return o;}
function solve(A,b){A=A.map((r,i)=>[...r,b[i]]);let n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let a=A[i][i];if(Math.abs(a)<1e-14)throw Error('singular');for(let k=i;k<=n;k++)A[i][k]/=a;for(let j=0;j<n;j++)if(j!==i){let c=A[j][i];for(let k=i;k<=n;k++)A[j][k]-=c*A[i][k];}}return A.map(r=>r[n]);}
function fit(D,ss){
 let rows=D.filter(r=>ss.includes(r.s)&&r.t>=2), M=[];
 for(let j=0;j<3;j++){
  let cells={};for(let r of rows)(cells[r.cell]??=[]).push(r);
  let stats={};for(let [key,R] of Object.entries(cells))stats[key]={p:phi(R[0].x,j).map((_,k)=>mean(R.map(r=>phi(r.x,j)[k]))),d:mean(R.map(r=>r.y[j]-r.x[j]))};
  let X=rows.map(r=>phi(r.x,j).map((v,k)=>v-stats[r.cell].p[k])), Y=rows.map(r=>r.y[j]-r.x[j]-stats[r.cell].d);
  let cols=X[0].map((_,k)=>X.map(r=>r[k])), scale=cols.map(c=>norm(c)/Math.sqrt(X.length));
  let Z=X.map(r=>r.map((v,k)=>scale[k]>1e-12?v/scale[k]:0));
  let W=[3,7,10].map(k=>solve(Array.from({length:k},(_,i)=>Array.from({length:k},(_,l)=>mean(Z.map(r=>r[i]*r[l]))+(i===l?.1:0))),Array.from({length:k},(_,i)=>mean(Z.map((r,n)=>r[i]*Y[n])))));
  let Q=[];function residual(c){let z=c.slice();for(let pass=0;pass<2;pass++)for(let q of Q){let a=dot(z,q);z=z.map((v,i)=>v-a*q[i]);}return z;}
  function append(c){let z=residual(c),n=norm(z);if(n>1e-10*Math.max(1,norm(c)))Q.push(z.map(v=>v/n));}
  for(let c of cols.slice(0,7))append(c);let base=Q.length, fractions=cols.slice(7).map(c=>norm(c)>0?norm(residual(c))/norm(c):0);
  for(let c of cols.slice(7))append(c);
  M.push({stats,scale,W,rank:{base,increment:Q.length-base,fractions,rows:X.length}});
 }return M;
}
function predict(r,M,j){let m=M[j],st=m.stats[r.cell],z=phi(r.x,j).map((v,k)=>m.scale[k]>1e-12?(v-st.p[k])/m.scale[k]:0),x=r.x[j];return [x,clip(x+st.d),...m.W.map(w=>clip(x+st.d+dot(w,z)))];}
function fold(D,s){
 let tr=seeds.filter(v=>v!==s), M=fit(D,tr), res=[[],[],[]];
 for(let inner of tr){let mi=fit(D,tr.filter(v=>v!==inner));for(let r of D.filter(r=>r.s===inner&&r.t>=2))for(let j=0;j<3;j++)res[j].push(predict(r,mi,j).map(p=>r.y[j]-p));}
 let records=[];for(let r of D.filter(r=>r.s===s&&r.t===3))for(let j=0;j<3;j++){let p=predict(r,M,j), pr=p.map((v,k)=>(1+res[j].filter(e=>Math.abs(clip(v+e[k])-r.x[j])>=.05-1e-12).length)/(res[j].length+2));records.push({seed:s,cell:r.cell,task:tasks[j],x:r.x[j],y:r.y[j],p,pr});}
 return {records,rank:M.map(m=>m.rank)};
}
let D=parse(input),records=[],rank=[],mutations=0;
for(let s of seeds){let f=fold(D,s);records.push(...f.records);rank.push({seed:s,rank:f.rank});
 let raw=JSON.parse(JSON.stringify(input));for(let file of raw.inputs){file.csv=file.csv.split('\n').map(l=>{let a=l.split(',');if(+a[0]===s&&+a[1]===3){let n=+a[7],c=+a[6]===0?n:0;a[6]=String(c);a[5]=String(c/n);return a.join(',');}return l;}).join('\n');}
 let altered=fold(parse(raw),s);for(let i=0;i<f.records.length;i++){let a=f.records[i],b=altered.records[i];if(JSON.stringify([a.p,a.pr])!==JSON.stringify([b.p,b.pr]))throw Error('leak');if(a.y!==b.y)mutations++;}
}
function losses(r,k){let e=+(Math.abs(r.y-r.x)>=.05-1e-12);return [(r.p[k]-r.y)**2,-e*Math.log(r.pr[k])-(1-e)*Math.log(1-r.pr[k]),(r.pr[k]-e)**2];}
let metrics={},contrasts={};for(let k=0;k<names.length;k++)metrics[names[k]]=[0,1,2].map(j=>mean(records.map(r=>losses(r,k)[j])));
for(let k=0;k<4;k++){let g=seeds.map(s=>[0,1,2].map(j=>mean(records.filter(r=>r.seed===s).map(r=>losses(r,k)[j]-losses(r,4)[j]))));contrasts[names[k]]={group:g,deleteOne:[0,1,2].map(j=>{let a=g.map((_,i)=>mean(g.filter((_,l)=>i!==l).map(v=>v[j])));return [Math.min(...a),Math.max(...a)];})};}
// Smooth bump logit perturbation preserves observations at p and other sample nodes; changes Jacobian.
let sigmoid=z=>1/(1+Math.exp(-z)), p=.5,r=.15;
function F(x,b){let t=(x-p)/r, bump=Math.abs(t)<1?Math.exp(1-1/(1-t*t)):0;return sigmoid(4*(.5+b*bump)*(x-p));}
let samples=[.1,.3,.5,.7,.9], synthetic=[0,1].map(b=>({b,observed:samples.map(x=>F(x,b)),derivative:(F(p+1e-6,b)-F(p-1e-6,b))/2e-6,exact:.5+b}));
if(JSON.stringify(synthetic[0].observed)!==JSON.stringify(synthetic[1].observed))throw Error('not equivalent');
return {records,rank,metrics,contrasts,mutations,events:records.filter(r=>Math.abs(r.y-r.x)>=.05-1e-12).length,synthetic,samples};
}
function plot(R){
let s=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="355" viewBox="0 0 900 355"><rect width="900" height="355" fill="white"/><g font-family="sans-serif" font-size="13" fill="#222"><text x="24" y="26" font-size="19">Conditional driver audit: seed transfer and residual design</text><text x="24" y="54">Held-out MSE × 1000 (lower is better)</text>'];
let entries=Object.entries(R.metrics),mx=Math.max(...entries.map(e=>e[1][0]));
entries.forEach(([n,v],i)=>{let y=72+i*43,w=225*v[0]/mx;s.push('<text x="24" y="'+(y+15)+'">'+n+'</text><rect x="128" y="'+y+'" width="'+w+'" height="22" fill="#0072b2"/><text x="'+(135+w)+'" y="'+(y+15)+'">'+(1000*v[0]).toFixed(3)+'</text>');});
s.push('<text x="480" y="54">Interaction feature norm surviving additive projection</text>');
let a=R.rank.flatMap(q=>q.rank.flatMap((v,j)=>v.fractions.map((f,i)=>({f,j,i,seed:q.seed}))));
for(let k=0;k<=4;k++){let x=515+k*84;s.push('<path d="M'+x+' 72 V288" stroke="#ddd"/><text x="'+x+'" y="306" text-anchor="middle">'+(k/4).toFixed(2)+'</text>');}
a.forEach((v,i)=>{let y=78+i*7.6;s.push('<circle cx="'+(515+336*v.f)+'" cy="'+y+'" r="3.2" fill="'+['#0072b2','#d55e00','#009e73'][v.j]+'"/>');});
s.push('<text x="480" y="330">27 feature diagnostics; three seed holdouts × three targets × three products</text></g></svg>');return s.join('')+'\n';
}
if(typeof module!=='undefined')module.exports={run,plot};
if(typeof require!=='undefined'&&require.main===module){const fs=require('fs');const o=process.argv[3];fs.mkdirSync(o,{recursive:true});const R=run(JSON.parse(fs.readFileSync(process.argv[2],'utf8')));fs.writeFileSync(o+'/results.json',JSON.stringify(R,null,2)+'\n');fs.writeFileSync(o+'/results.svg',plot(R));}
