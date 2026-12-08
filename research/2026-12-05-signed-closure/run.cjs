function run(D){
 const avg=a=>a.reduce((s,v)=>s+v,0)/a.length,clip=x=>Math.max(0,Math.min(100,x)),range=n=>Array.from({length:n},(_,i)=>i),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 function solve(A,b){A=A.map((r,i)=>[...r,b[i]]);let n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let v=A[i][i];if(Math.abs(v)<1e-14)throw Error("singular");for(let k=i;k<=n;k++)A[i][k]/=v;for(let j=0;j<n;j++)if(j!==i){v=A[j][i];for(let k=i;k<=n;k++)A[j][k]-=v*A[i][k]}}return A.map(a=>a[n])}
 function ridge(X,y,alpha){let mu=X[0].map((_,j)=>avg(X.map(x=>x[j]))),sd=mu.map((m,j)=>Math.sqrt(avg(X.map(x=>(x[j]-m)**2)))||1),Z=X.map(x=>x.map((v,j)=>(v-mu[j])/sd[j])),ym=avg(y),A=mu.map((_,i)=>mu.map((_,j)=>avg(Z.map(z=>z[i]*z[j]))+(i===j?alpha:0))),b=mu.map((_,i)=>avg(Z.map((z,j)=>z[i]*(y[j]-ym)))),beta=solve(A,b);return x=>ym+dot(beta,x.map((v,j)=>(v-mu[j])/sd[j]))}
 const rows=D.rows.map(([model,method,a,sd])=>({model,method,x:a.slice(3,6),v:a.slice(3,6).map((x,j)=>x-a[j]),y:a.slice(6),sd:sd.slice(6)}));
 const methods=["persistence","historical","common","symmetricLinear","symmetricQuadratic","labeledAdditive","labeledFull","symmetricPlusContrast"],grid=[100,10,1,.1,.01];
 function features(w,j,m,g){let x=w.x[j],v=w.v[j],cat=g==="method"?range(D.models.length).map(k=>+(w.model===k)):range(D.methods.length).map(k=>+(w.method===k)),[k,l]=range(3).filter(k=>k!==j),p=w.x[k],q=w.x[l],s=w.v[k],t=w.v[l],base=[x,v,x*x,v*v,x*v,...cat];
 if(m==="common")return base;
 if(m==="labeledAdditive"||m==="labeledFull")return [...base,p,q,s,t,...(m==="labeledFull"?[v*s,v*t,s*t]:[])];
 const sym=[...base,p+q,s+t];
 if(m==="symmetricLinear")return sym;
 sym.push(v*(s+t),s*t);
 if(m==="symmetricPlusContrast")sym.push(p-q,s-t,v*(s-t));
 return sym;
 }
 function fit(train,j,m,g,a){if(m==="persistence")return w=>w.x[j];let y=train.map(w=>w.y[j]-w.x[j]);if(m==="historical"){let z=avg(y);return w=>clip(w.x[j]+z)}let p=ridge(train.map(w=>features(w,j,m,g)),y,a);return w=>clip(w.x[j]+p(features(w,j,m,g)))}
 function outer(g,mut){let out=[],groups=[...new Set(rows.map(w=>w[g]))];for(const k of groups){let train=rows.filter(w=>w[g]!==k),test=rows.filter(w=>w[g]===k).map(w=>mut?{...w,y:w.y.map(x=>100-x)}:w);
 for(let j=0;j<3;j++)for(const m of methods){function inner(a){let rr=[];for(const l of groups.filter(l=>l!==k)){let p=fit(train.filter(w=>w[g]!==l),j,m,g,a);for(const w of train.filter(w=>w[g]===l))rr.push(w.y[j]-p(w))}return rr}
 let a=1,res=inner(a);if(!["persistence","historical"].includes(m)){let best=Infinity;for(const v of grid){let rr=inner(v),loss=avg(rr.map(x=>x*x));if(loss<best-1e-10){best=loss;a=v;res=rr}}}
 let p=fit(train,j,m,g,a);for(const w of test){let point=p(w),pr=(1+res.filter(e=>Math.abs(clip(point+e)-w.x[j])>=5).length)/(2+res.length);out.push({design:g,fold:k,model:w.model,method:w.method,task:j,predictor:m,alpha:a,point,pr,origin:w.x[j],actual:w.y[j],sd:w.sd[j],event:+(Math.abs(w.y[j]-w.x[j])>=5)})}}}return out}
 let forecasts=[],metrics={},comparisons={},mutation=0;
 const pointloss=r=>(r.point-r.actual)**2,logloss=(r,e=r.event)=>-Math.log(e?r.pr:1-r.pr),brier=(r,e=r.event)=>(r.pr-e)**2;
 for(const g of ["method","model"]){let rr=outer(g,false),mut=outer(g,true);if(rr.some((r,i)=>r.point!==mut[i].point||r.pr!==mut[i].pr||r.alpha!==mut[i].alpha))throw Error("destination leakage");mutation+=rr.length;forecasts.push(...rr);
 const sel=m=>rr.filter(r=>r.predictor===m),score=a=>({n:a.length,mse:avg(a.map(pointloss)),brier:avg(a.map(r=>brier(r))),log:avg(a.map(r=>logloss(r)))});
 metrics[g]=Object.fromEntries(methods.map(m=>[m,score(sel(m))]));
 comparisons[g]={};
 for(const candidate of ["labeledFull","symmetricPlusContrast","symmetricQuadratic"]){let n=sel(candidate);comparisons[g][candidate]={};
 for(const m of methods.filter(m=>m!==candidate)){let b=sel(m),pair=n.map((r,i)=>[b[i],r]);if(pair.some(([a,b])=>a.model!==b.model||a.method!==b.method||a.task!==b.task))throw Error("pair mismatch");let diff=([a,b])=>pointloss(a)-pointloss(b),v=avg(pair.map(diff)),rad=avg(pair.map(([a,b])=>2*Math.abs(a.point-b.point)*b.sd/Math.sqrt(3))),del=[...new Set(n.map(r=>r.fold))].map(k=>avg(pair.filter(p=>p[1].fold!==k).map(diff)));
 let er=pair.map(([a,b])=>{let lo=Math.max(0,b.actual-b.sd/Math.sqrt(3)),hi=Math.min(100,b.actual+b.sd/Math.sqrt(3)),mindist=lo<=b.origin&&hi>=b.origin?0:Math.min(Math.abs(lo-b.origin),Math.abs(hi-b.origin)),maxdist=Math.max(Math.abs(lo-b.origin),Math.abs(hi-b.origin));let labels=mindist>=5?[1]:maxdist<5?[0]:[0,1];let vals=labels.map(e=>logloss(a,e)-logloss(b,e));return [Math.min(...vals),Math.max(...vals)]});
 comparisons[g][candidate][m]={difference:v,deleteRange:[Math.min(...del),Math.max(...del)],targetOnlyRange:[v-rad,v+rad],logAdvantage:avg(pair.map(([a,b])=>logloss(a)-logloss(b))),eventLogRange:[avg(er.map(x=>x[0])),avg(er.map(x=>x[1]))]};
 }}
 }
 let systems=[],counts={},maxForced=0,examples=[];
 function rho(a,d,b){let tr=a+d,det=a*d-b,disc=tr*tr-4*det;return disc<0?Math.sqrt(det):Math.max(Math.abs((tr+Math.sqrt(disc))/2),Math.abs((tr-Math.sqrt(disc))/2))}
 const cls=r=>r>1+1e-10?"unstable":r<1-1e-10?"stable":"critical";
 for(const a of [.1,.2,.5,.8,.9])for(const d of [.1,.2,.5,.8,.9])for(const b of [-1.2,-1,-.5,-.2,-.05,.05,.2,.5,1,1.2]){
 let r=rho(a,d,b),r0=Math.abs(a+b/(1-d)),key=cls(r)+"/"+cls(r0);counts[key]=(counts[key]||0)+1;
 let jury=[1-a-d+a*d-b,1+a+d+a*d-b,1-a*d+b];if(cls(r)==="stable"!==jury.every(v=>v>1e-10)&&cls(r)!=="critical")throw Error("Jury mismatch");
 let x=.03,q=.02,forced=0,roll=0,xx=[x],qq=[q],zz=[x],anchor=[x];let H=z=>{let l=-1,h=1;for(let i=0;i<56;i++){let m=(l+h)/2;if(Math.tanh(z+d*m)>m)l=m;else h=m}return(l+h)/2};
 const recurrence=(x,y)=>Math.tanh(a*y+b*Math.tanh(x+d*(Math.atanh(y)-a*x)/b));
 for(let i=0;i<100;i++){let xn=Math.tanh(a*x+b*q),qn=Math.tanh(x+d*q);if(i===0)zz.push(xn);else{forced=Math.max(forced,Math.abs(xn-recurrence(xx[i-1],x)));zz.push(recurrence(zz[i-1],zz[i]));roll=Math.max(roll,Math.abs(xn-zz[i+1]))}anchor.push(Math.tanh(a*anchor[i]+b*H(anchor[i])));x=xn;q=qn;xx.push(x);qq.push(q)}
 maxForced=Math.max(maxForced,forced);if(forced>1e-11)throw Error("exact delay mismatch");
 systems.push({a,d,b,c:1,rho:r,anchorRho:r0,full:cls(r),anchor:cls(r0),jury,forcedError:forced,rolloutError:roll});
 if((a===.9&&d===.2&&b===-1)||(a===.2&&d===.9&&b===-.2))examples.push({a,d,b,rho:r,anchorRho:r0,x:xx,q:qq,delay:zz,instant:anchor});
 }
 return {metrics,comparisons,mutation,counts,maxForced,systems,examples,forecasts};
}
function plot(R){
 const t=(x,y,s,z=14)=>'<text x="'+x+'" y="'+y+'" font-size="'+z+'" fill="#17242e">'+s+'</text>',rect=(x,y,w,h,c)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>';
 let out='<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1050" viewBox="0 0 1000 1050" font-family="sans-serif"><rect width="1000" height="1050" fill="white"/>'+t(20,35,"Signed feedback and capability-label ablation",25);
 for(const [i,e] of R.examples.entries()){
 let y=85+i*255,x0=70,w=880,h=170,mid=y+100;
 out+=t(20,y-12,"A"+(i+1)+". a="+e.a+", d="+e.d+", b="+e.b+"; full radius "+e.rho.toFixed(3)+", static "+e.anchorRho.toFixed(3),17);
 for(const v of [-1,0,1]){let yy=mid-v*h/2;out+='<path d="M'+x0+' '+yy+'H'+(x0+w)+'" stroke="#ccd4dc" fill="none"/>'+t(25,yy+5,v);}
 for(const [key,c,dash] of [["x","#0072b2",""],["delay","#009e73",' stroke-dasharray="5 4"'],["instant","#d55e00",""]]){out+='<path d="M'+e[key].map((v,j)=>(x0+j*w/100)+","+(mid-v*h/2)).join(" L")+'" fill="none" stroke="'+c+'" stroke-width="2"'+dash+'/>'}
 out+=t(x0,y+211,"0")+t(900,y+211,"100 updates");
 }
 out+=t(20,600,"Blue: full x; dashed green: exact two-history x; orange: instantaneous equilibrium closure",15);
 for(const [i,g] of ["method","model"].entries()){
 let x=20+i*495,y=640,rows=Object.entries(R.metrics[g]).sort((a,b)=>a[1].mse-b[1].mse),max=Math.max(...rows.map(v=>v[1].mse));
 out+=t(x,y,"B"+(i+1)+". Held-"+g+" MSE (pp squared)",18);
 for(const [j,[k,v]] of rows.entries()){let yy=y+17+j*43;out+=t(x,yy+13,k,13)+rect(x+160,yy,260*v.mse/max,19,k==="labeledFull"?"#0072b2":k==="symmetricQuadratic"?"#009e73":"#9aa5b1")+t(x+425,yy+14,v.mse.toFixed(2),13)}
 }
 return out+"</svg>\n";
}
function archive(R){let {forecasts,...summary}=R;return {json:JSON.stringify(summary,null,2)+"\n",csv:Object.keys(forecasts[0]).join(",")+"\n"+forecasts.map(row=>Object.values(row).join(",")).join("\n")+"\n",svg:plot(R)}}
module.exports={run,plot,archive};
if(require.main===module){const fs=require("fs"),p=require("path"),D=JSON.parse(fs.readFileSync(p.join(__dirname,"../2026-12-05-hankel-certification/input.json"),"utf8")),A=archive(run(D));for(const [k,name] of Object.entries({json:"results.json",csv:"forecasts.csv",svg:"results.svg"}))fs.writeFileSync(p.join(__dirname,name),A[k]);}
