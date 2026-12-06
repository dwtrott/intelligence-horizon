const data=[[14.23,1.71],[13.2,1.78],[13.16,2.36],[14.37,1.95],[13.24,2.59],[14.2,1.76],[14.39,1.87],[14.06,2.15],[14.83,1.64],[13.86,1.35],[14.1,2.16],[14.12,1.48],[13.75,1.73],[14.75,1.73],[14.38,1.87],[13.63,1.81],[14.3,1.92],[13.83,1.57],[14.19,1.59],[13.64,3.1],[14.06,1.63],[12.93,3.8],[13.71,1.86],[12.85,1.6],[13.5,1.81],[13.05,2.05],[13.39,1.77],[13.3,1.72],[13.87,1.9],[14.02,1.68],[13.73,1.5],[13.58,1.66],[13.68,1.83],[13.76,1.53],[13.51,1.8],[13.48,1.81],[13.28,1.64],[13.05,1.65],[13.07,1.5],[14.22,3.99],[13.56,1.71],[13.41,3.84],[13.88,1.89],[13.24,3.98],[13.05,1.77],[14.21,4.04],[14.38,3.59],[13.9,1.68],[14.1,2.02],[13.94,1.73],[13.05,1.73],[13.83,1.65],[13.82,1.75],[13.77,1.9],[13.74,1.67],[13.56,1.73],[14.22,1.7],[13.29,1.97],[13.72,1.43],[12.37,0.94],[12.33,1.1],[12.64,1.36],[13.67,1.25],[12.37,1.13],[12.17,1.45],[12.37,1.21],[13.11,1.01],[12.37,1.17],[13.34,0.94],[12.21,1.19],[12.29,1.61],[13.86,1.51],[13.49,1.66],[12.99,1.67],[11.96,1.09],[11.66,1.88],[13.03,0.9],[11.84,2.89],[12.33,0.99],[12.7,3.87],[12,0.92],[12.72,1.81],[12.08,1.13],[13.05,3.86],[11.84,0.89],[12.67,0.98],[12.16,1.61],[11.65,1.67],[11.64,2.06],[12.08,1.33],[12.08,1.83],[12,1.51],[12.69,1.53],[12.29,2.83],[11.62,1.99],[12.47,1.52],[11.81,2.12],[12.29,1.41],[12.37,1.07],[12.29,3.17],[12.08,2.08],[12.6,1.34],[12.34,2.45],[11.82,1.72],[12.51,1.73],[12.42,2.55],[12.25,1.73],[12.72,1.75],[12.22,1.29],[11.61,1.35],[11.46,3.74],[12.52,2.43],[11.76,2.68],[11.41,0.74],[12.08,1.39],[11.03,1.51],[11.82,1.47],[12.42,1.61],[12.77,3.43],[12,3.43],[11.45,2.4],[11.56,2.05],[12.42,4.43],[13.05,5.8],[11.87,4.31],[12.07,2.16],[12.43,1.53],[11.79,2.13],[12.37,1.63],[12.04,4.3],[12.86,1.35],[12.88,2.99],[12.81,2.31],[12.7,3.55],[12.51,1.24],[12.6,2.46],[12.25,4.72],[12.53,5.51],[13.49,3.59],[12.84,2.96],[12.93,2.81],[13.36,2.56],[13.52,3.17],[13.62,4.95],[12.25,3.88],[13.16,3.57],[13.88,5.04],[12.87,4.61],[13.32,3.24],[13.08,3.9],[13.5,3.12],[12.79,2.67],[13.11,1.9],[13.23,3.3],[12.58,1.29],[13.17,5.19],[13.84,4.12],[12.45,3.03],[14.34,1.68],[13.48,1.67],[12.36,3.83],[13.69,3.26],[12.85,3.27],[12.96,3.45],[13.78,2.76],[13.73,4.36],[13.45,3.7],[12.82,3.37],[13.58,2.58],[13.4,4.6],[12.2,3.03],[12.77,2.39],[14.16,2.51],[13.71,5.65],[13.4,3.91],[13.27,4.28],[13.17,2.59],[14.13,4.1]];
function run(data){
 const W=[2.2,-.6,3.6,-.8], eta=1e-5, M=5, N=2048;
 const rng=(seed)=>()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
 const random=rng(831), mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const F=(x,g)=>[Math.tanh(g*(W[0]*x[0]+W[1]*x[1])),Math.tanh(g*(W[2]*x[0]+W[3]*x[1]))];
 const rho=([a,b,c,d])=>{let t=a+d,D=a*d-b*c,q=t*t-4*D;return q<0?Math.sqrt(D):Math.max(Math.abs((t+Math.sqrt(q))/2),Math.abs((t-Math.sqrt(q))/2))};
 const margin=([a,b,c,d])=>{let m=Infinity;for(let k=0;k<N;k++){let z=2*Math.PI*k/N,x=Math.cos(z),y=Math.sin(z),tr=(x-a)**2+(x-d)**2+2*y*y+b*b+c*c,dr=(x-a)*(x-d)-y*y-b*c,di=y*(2*x-a-d),det=dr*dr+di*di;let big=(tr+Math.sqrt(Math.max(0,tr*tr-4*det)))/2;m=Math.min(m,Math.sqrt(det/big))}return m-Math.PI/N};
 const measurements=[];let rand=rng(73);
 for(let g of [.9,.95,.98,.99,1,1.01,1.02,1.05,1.1])for(let h of [.005,.01,.02,.04,.08,.16]){
 let err=2*(M**3*h*h/3+eta/h), cert=0,wrong=0,naiveWrong=0,abstain=0,maxError=0;
 for(let rep=0;rep<30;rep++){
 let J=W.map(w=>Math.tanh(g*w*h)/h+eta*(rand()-rand())/h);
 let rr=rho(J), m=margin(J), result=m>err?(rr>1?1:-1):0, truth=Math.sign(g-1);
 maxError=Math.max(maxError,Math.hypot(...J.map((j,i)=>j-g*W[i])));
 if(result){cert++;if(result!==truth)wrong++}else abstain++;
 if(Math.sign(rr-1)!==truth)naiveWrong++;
 }measurements.push({g,h,errorBound:err,cert,wrong,naiveWrong,abstain,maxError});
 }
 const branches=[];
 for(let g of [.99,.995,.998,.999,.9995,1.0005,1.001,1.002,1.005,1.01]){
 for(let model of ["full","orthogonal","oblique"]){
 let coef=model==="orthogonal"?17/15:-5/3;
 if((g-1)/coef<=0){branches.push({g,model,s:0,rho:g,residual:0,nonzero:false});continue}
 let s=Math.sqrt((g-1)/coef), x=[s,2*s], residual=0, R;
 if(model==="full"){
 for(let t=0;t<30;t++){let y=F(x,g), f=y.map((v,i)=>v-x[i]),a=g*(1-y[0]**2)*W[0]-1,b=g*(1-y[0]**2)*W[1],c=g*(1-y[1]**2)*W[2],d=g*(1-y[1]**2)*W[3]-1,det=a*d-b*c;if(Math.hypot(...f)<1e-14)break;x=[x[0]-(d*f[0]-b*f[1])/det,x[1]-(-c*f[0]+a*f[1])/det]}
 let y=F(x,g);s=3*x[0]-x[1];residual=Math.hypot(...y.map((v,i)=>v-x[i]));R=rho(W.map((w,i)=>g*(1-y[i>>1]**2)*w))
 }else{
 let l=model==="orthogonal"?[.2,.4]:[3,-1];
 for(let t=0;t<30;t++){let y=[Math.tanh(g*s),Math.tanh(2*g*s)],f=l[0]*y[0]+l[1]*y[1]-s,der=g*(l[0]*(1-y[0]**2)+2*l[1]*(1-y[1]**2));if(Math.abs(f)<1e-14)break;s-=f/(der-1)}
 let y=[Math.tanh(g*s),Math.tanh(2*g*s)];residual=Math.abs(l[0]*y[0]+l[1]*y[1]-s);R=Math.abs(g*(l[0]*(1-y[0]**2)+2*l[1]*(1-y[1]**2)))
 }if(!(s>1e-5&&residual<1e-10))throw Error("branch failed");branches.push({g,model,s,rho:R,residual,nonzero:true})
 }}
 const ids=data.map((_,i)=>i);for(let i=ids.length-1;i>0;i--){let j=Math.floor(random()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]}
 const train=ids.slice(0,106),val=ids.slice(106,142),test=ids.slice(142),mu=[0,1].map(j=>mean(train.map(i=>data[i][j]))),sd=[0,1].map(j=>Math.sqrt(mean(train.map(i=>(data[i][j]-mu[j])**2))));
 function panel(is,gs,hs){return is.flatMap(id=>{let p=data[id].map((v,j)=>(v-mu[j])/sd[j]),n=Math.hypot(...p);return gs.flatMap(g=>hs.map(h=>{let x=p.map(v=>h*v/n);return {id,g,h,x,y:F(x,g)}}))})}
 const tr=panel(train,[.8,.96,1.04,1.2],[.02,.08,.2]),va=panel(val,[.9,1.1],[.12]),te=panel(test,[.98,1.02],[.04,.3]);
 const methods=["persistence","history","common","additive","full"];
 function feat(row,j,m){let a=row.g*row.x[j],b=row.g*row.x[1-j];return m==="common"?[1,a,a*a,a**3,row.g,row.g**2,a*row.g]:m==="additive"?[1,a,b,a**3,b**3]:[1,a,b,a**3,a*a*b,a*b*b,b**3]}
 function fit(rows,j,m){let X=rows.map(r=>feat(r,j,m)),n=X[0].length,A=Array.from({length:n},(_,k)=>Array.from({length:n+1},(_,l)=>l===n?X.reduce((s,x,i)=>s+x[k]*rows[i].y[j],0):X.reduce((s,x)=>s+x[k]*x[l],0)+(k===l?1e-8:0)));
 for(let k=0;k<n;k++){let p=k;for(let l=k+1;l<n;l++)if(Math.abs(A[l][k])>Math.abs(A[p][k]))p=l;[A[k],A[p]]=[A[p],A[k]];let v=A[k][k];A[k]=A[k].map(x=>x/v);for(let l=0;l<n;l++)if(l!==k){v=A[l][k];A[l]=A[l].map((x,i)=>x-v*A[k][i])}}return A.map(r=>r[n])}
 let predictions=[];
 for(let m of methods)for(let j=0;j<2;j++){let beta=m==="persistence"||m==="history"?null:fit(tr,j,m),avg=mean(tr.map(r=>r.y[j])),predict=r=>m==="persistence"?r.x[j]:m==="history"?avg:feat(r,j,m).reduce((s,x,k)=>s+x*beta[k],0);
 let cuts=[-.1,-.02,0,.02,.1],bin=r=>cuts.filter(c=>Math.abs(predict(r))-Math.abs(r.x[j])>c).length, counts=Array.from({length:6},()=>[1,2]);for(let r of va){let b=bin(r);counts[b][0]+=+(Math.abs(r.y[j])>Math.abs(r.x[j]));counts[b][1]++}
 for(let r of te){let y=r.y[j],pred=predict(r),event=+(Math.abs(y)>Math.abs(r.x[j])),b=bin(r),p=counts[b][0]/counts[b][1];predictions.push({method:m,id:r.id,g:r.g,h:r.h,j,x:r.x[j],other:r.x[1-j],y,pred,event,p,mse:(pred-y)**2,brier:(p-event)**2,log:-(event*Math.log(p)+(1-event)*Math.log(1-p))})}}
 const metrics=methods.map(m=>{let a=predictions.filter(r=>r.method===m);return {method:m,...Object.fromEntries(["mse","brier","log"].map(k=>[k,mean(a.map(r=>r[k]))])),small:mean(a.filter(r=>r.h===.04).map(r=>r.mse)),large:mean(a.filter(r=>r.h===.3).map(r=>r.mse))}});
 let boot=[],br=rng(22);for(let m of methods.filter(m=>m!=="full"))for(let key of ["mse","brier","log"]){let diff=test.map(id=>mean(predictions.filter(r=>r.method===m&&r.id===id).map(r=>r[key]))-mean(predictions.filter(r=>r.method==="full"&&r.id===id).map(r=>r[key])));let b=Array.from({length:1000},()=>mean(diff.map(()=>diff[Math.floor(br()*diff.length)]))).sort((a,b)=>a-b);boot.push({baseline:m,metric:key,advantage:mean(diff),lo:b[25],hi:b[974]})}
 return {measurements,branches,metrics,boot,predictions,split:{train,val,test,mu,sd}};
}
const result=run(data); require('fs').writeFileSync('results.json',JSON.stringify(result,null,2)+'\n');
