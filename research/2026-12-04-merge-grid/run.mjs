export function run(d, mutate=false) {
const models=['persistence','historical','null','interaction'];
const score=(p,a,i,j)=>d.scores[p][a][4*i+j]*(mutate&&a>=4?-1:1)+(mutate&&a>=4?1.5:0);
const obs=(p,a,b,i,j)=>({p,i,j,a:d.alphas[a],h:+(d.alphas[b]-d.alphas[a]).toFixed(1),x:score(p,a,i,j),y:score(p,b,i,j)});
const mean=v=>v.reduce((s,x)=>s+x,0)/v.length;
const features=(r,m)=>{let i=r.i,j=r.j;let v=[r.p,r.a,r.h,r.x,r.x*r.x,i,j,i*i,j*j];if(m==='interaction')v.push(i*j,r.p*i*j);return v};
function fit(rows,m) {
 const X=rows.map(r=>features(r,m)),k=X[0].length;
 const mu=X[0].map((_,j)=>mean(X.map(x=>x[j])));
 const sd=mu.map((v,j)=>Math.sqrt(mean(X.map(x=>(x[j]-v)**2)))||1);
 const design=r=>[1,...features(r,m).map((x,j)=>(x-mu[j])/sd[j])];
 const Z=rows.map(design),Y=rows.map(r=>r.y-r.x);
 const A=Array.from({length:k+1},(_,i)=>Array.from({length:k+2},(_,j)=>j===k+1?mean(Z.map((z,t)=>z[i]*Y[t])):mean(Z.map(z=>z[i]*z[j]))+(i===j&&i>0?.1:0)));
 for(let i=0;i<=k;i++){let p=i;for(let j=i+1;j<=k;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let a=A[i][i];if(Math.abs(a)<1e-12)throw Error('singular');A[i]=A[i].map(x=>x/a);for(let j=0;j<=k;j++)if(j!==i){let f=A[j][i];A[j]=A[j].map((x,l)=>x-f*A[i][l]);}}
 const w=A.map(a=>a[k+1]);return r=>Math.max(0,r.x+design(r).reduce((s,x,j)=>s+x*w[j],0));
}
const preds=[];
for(let fold=0;fold<4;fold++){
 let train=[],test=[];
 for(let p=0;p<2;p++)for(let i=0;i<4;i++)for(let j=0;j<4;j++){
 if((i+j)%4===fold){for(let b of [4,5])test.push(obs(p,3,b,i,j));}
 else for(let [a,b] of [[0,1],[1,3],[0,3]])train.push(obs(p,a,b,i,j));
 }
 const hist=Object.fromEntries([.2,.4].map(h=>[h,mean(train.filter(r=>r.h===h).map(r=>r.y-r.x))]));
 const fs={persistence:r=>r.x,historical:r=>Math.max(0,r.x+hist[r.h]),null:fit(train,'null'),interaction:fit(train,'interaction')};
 for(let m of models){
 const residual=train.map(r=>({h:r.h,e:r.y-fs[m](r)}));
 for(let r of test){let pred=fs[m](r),res=residual.filter(a=>a.h===r.h),prob=(1+res.filter(a=>pred+a.e<=r.x-.2+1e-12).length)/(res.length+2);preds.push({...r,fold,m,pred,prob,event:r.y<=r.x-.2+1e-12?1:0});}
 }
}
function metric(p){return {mse:mean(p.map(r=>(r.pred-r.y)**2)),logloss:mean(p.map(r=>-r.event*Math.log(r.prob)-(1-r.event)*Math.log(1-r.prob))),brier:mean(p.map(r=>(r.prob-r.event)**2))}}
const summarize=f=>Object.fromEntries(models.map(m=>[m,metric(preds.filter(r=>r.m===m&&f(r)))]));
const summary=summarize(()=>true);
const groups={pair:[0,1].map(p=>summarize(r=>r.p===p)),fold:[0,1,2,3].map(p=>summarize(r=>r.fold===p)),horizon:[.2,.4].map(h=>summarize(r=>r.h===h)),excludeRow:[0,1,2,3].map(i=>summarize(r=>r.i!==i)),excludeCol:[0,1,2,3].map(j=>summarize(r=>r.j!==j))};
const tau=[.5,2,3.5],w=[.25,.5,.25],mom=[0,1,2,3,4].map(j=>tau.reduce((s,t,i)=>s+w[i]*t**j,0));
const mu=mom[1]/mom[0],variance=mom[2]/mom[0]-mu*mu;
const transfer=(f,t,w)=>t.reduce((s,v,i)=>[s[0]+w[i]/(1+(f*v)**2),s[1]-w[i]*f*v/(1+(f*v)**2)],[0,0]);
const sweep=Array.from({length:61},(_,j)=>{let f=10**(-3+j/20),full=transfer(f,tau,w),one=transfer(f,[mu],[1]),two=transfer(f,[mu-Math.sqrt(variance),mu+Math.sqrt(variance)],[.5,.5]);return {f,full,one,two,errOne:Math.hypot(full[0]-one[0],full[1]-one[1]),errTwo:Math.hypot(full[0]-two[0],full[1]-two[1])}});
return {n:preds.length/4,events:preds.filter(r=>r.m==='null'&&r.event).length,summary,groups,preds,mom,mu,variance,sweep};
}
export function plot(r){
const colors=['#0072B2','#D55E00','#009E73','#7b61a8'];
const models=Object.keys(r.summary),max=Math.max(...models.map(m=>r.summary[m].mse));
let svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 380" font-family="sans-serif" font-size="13"><rect width="920" height="380" fill="white"/><text x="30" y="24" font-size="17" font-weight="bold">Static merge-score extrapolation (published rounded grid)</text>';
models.forEach((m,i)=>{let v=r.summary[m].mse;svg+='<text x="30" y="'+(65+i*59)+'">'+m+'</text><rect x="30" y="'+(73+i*59)+'" width="'+(v/max*345)+'" height="22" fill="'+colors[i]+'"/><text x="'+(36+v/max*345)+'" y="'+(89+i*59)+'">'+v.toFixed(5)+'</text>'});
svg+='<text x="30" y="320">MSE (normalized score units squared); lower is better</text><text x="480" y="24" font-size="17" font-weight="bold">Positive memory reduction: transfer error</text>';
const X=f=>510+(Math.log10(f)+3)/3*370,Y=e=>310-(Math.log10(Math.max(e,1e-13))+13)/13*260;
for(let j=0;j<=3;j++)svg+='<line x1="'+X(10**(j-3))+'" x2="'+X(10**(j-3))+'" y1="50" y2="310" stroke="#ddd"/><text x="'+X(10**(j-3))+'" y="330" text-anchor="middle">10^'+(j-3)+'</text>';
for(let j=0;j<=12;j+=3)svg+='<line x1="510" x2="880" y1="'+Y(10**(-j))+'" y2="'+Y(10**(-j))+'" stroke="#ddd"/><text x="505" y="'+(Y(10**(-j))+4)+'" text-anchor="end">10^'+(-j)+'</text>';
for(let [key,c] of [['errOne','#D55E00'],['errTwo','#0072B2']])svg+='<polyline fill="none" stroke="'+c+'" stroke-width="2.5" points="'+r.sweep.map(s=>X(s.f)+','+Y(s[key])).join(' ')+'"/>';
svg+='<text x="520" y="355" fill="#D55E00">One pole</text><text x="620" y="355" fill="#0072B2">Two poles</text><text x="730" y="355">Frequency (rad/time)</text></svg>';return svg;
}

import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)) {const d=JSON.parse(readFileSync(process.argv[2],'utf8')),out=process.argv[3];mkdirSync(out,{recursive:true});const r=run(d),s=run(d,true);if(r.preds.some((p,i)=>p.pred!==s.preds[i].pred||p.prob!==s.preds[i].prob))throw Error('leakage');writeFileSync(out+'/results.json',JSON.stringify(r,null,2)+'\n');writeFileSync(out+'/results.svg',plot(r)+'\n');}
