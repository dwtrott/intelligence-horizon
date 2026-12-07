function run(){
 const models={teacher:{a:.737,b:.963,alpha:1,c:1/3,e:0,w:.8,v:-1.2},learned:{a:.737,b:.963,alpha:.9996524136627343,c:.3342345612996507,e:-.0010771231488271027,w:.7999992576383572,v:-1.1991690684233256}};
 const add=(a,b)=>[a[0]+b[0],a[1]+b[1]],mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]],sc=(a,s)=>[a[0]*s,a[1]*s],conj=a=>[a[0],-a[1]],div=(a,b)=>sc(mul(a,conj(b)),1/(b[0]**2+b[1]**2)),dot=(a,b)=>a.reduce((s,v,i)=>add(s,mul(v,b[i])),[0,0]);
 function bis(f,a,b){const sign=f(a);if(sign*f(b)>0)throw Error("bracket");for(let i=0;i<60;i++){const m=(a+b)/2;if(f(m)*sign>0)a=m;else b=m;}return(a+b)/2;}
 const powers=[[0,0],[1,0],[0,1],[2,0],[1,1],[0,2],[3,0],[2,1],[1,2],[0,3]],zero=()=>Array(10).fill(0),index=(a,b)=>powers.findIndex(p=>p[0]===a&&p[1]===b),pa=(a,b)=>a.map((v,i)=>v+b[i]),ps=(a,k)=>a.map(v=>v*k);
 function pm(a,b){let c=zero();for(let i=0;i<10;i++)for(let j=0;j<10;j++){if(powers[i][0]+powers[i][1]+powers[j][0]+powers[j][1]>3)continue;c[index(powers[i][0]+powers[j][0],powers[i][1]+powers[j][1])]+=a[i]*b[j];}return c;}
 const pc=k=>[k,0,0,0,0,0,0,0,0,0];
 function at(m,x){
  const {a,b,alpha,c,e,w,v}=m,t=1-x*x,mu=Math.atanh(x)/x-alpha-(c+w+v)*x*x-e*x**4,g=[Math.atanh(x)/x+2*c*x*x+4*e*x**4,x*w,x*v];
  const A=t*g[0],B=t*g[1],C=t*g[2],E=2*(1-a)*x,F=2*(1-b)*x;
  const r=bis(k=>(k-A)*(k-a)*(k-b)-B*E*(k-b)-C*F*(k-a),0,.8),s=A+a+b-r,p=(A*a*b-B*E*b-C*F*a)/r;
  const lam=[s/2,Math.sqrt(p-s*s/4)];if(!Number.isFinite(lam[1]))throw Error("noncomplex");
  let q=[[1,0],div([E,0],add(lam,[-a,0])),div([F,0],add(lam,[-b,0]))];q=q.map(k=>sc(k,1/Math.sqrt(q.reduce((s,v)=>s+v[0]**2+v[1]**2,0))));
  let l=[[1,0],div([B,0],add(lam,[-a,0])),div([C,0],add(lam,[-b,0]))];const ln=dot(l,q);l=l.map(k=>div(k,ln));
  let sv=[1,E/(r-a),F/(r-b)];const sn=Math.hypot(...sv);sv=sv.map(k=>k/sn);
  let mv=[1,B/(r-a),C/(r-b)];const mn=mv.reduce((s,v,i)=>s+v*sv[i],0);mv=mv.map(k=>k/mn);
  const dg=u=>dot(g.map(v=>[v,0]),u);
  function bil(u,h){const dd=add(sc(mul(u[0],h[0]),6*c*x+20*e*x**3),add(sc(add(mul(u[0],h[1]),mul(u[1],h[0])),w),sc(add(mul(u[0],h[2]),mul(u[2],h[0])),v)));return [add(sc(mul(dg(u),dg(h)),-2*x*t),sc(dd,t)),sc(mul(u[0],h[0]),2*(1-a)),sc(mul(u[0],h[0]),2*(1-b))];}
  const mr=mv.map(v=>[v,0]),h20=div(dot(mr,bil(q,q)),add(mul(lam,lam),[-r,0])),h11=div(dot(mr,bil(q,q.map(conj))),[p-r,0]); // parameter-dependent graph: |lambda|^2-r
  function graph(u,v){return h20[0]*(u*u-v*v)-2*h20[1]*u*v+h11[0]*(u*u+v*v);}
  function lift(u,v){const h=graph(u,v);return q.map((z,i)=>2*(z[0]*u-z[1]*v)+sv[i]*h);}
  function project(Y){return dot(l,Y.map(k=>[k,0]));}
  function full(Y){const X=x+Y[0],Z=x*x+Y[1],V=x*x+Y[2];return [Math.tanh((alpha+mu)*X+c*X**3+e*X**5+X*(w*Z+v*V))-x,a*Z+(1-a)*X*X-x*x,b*V+(1-b)*X*X-x*x];}
  function compile(corrected){
   const D=q.map((z,i)=>[0,2*z[0],-2*z[1],...(corrected?[sv[i]*(h20[0]+h11[0]),-2*sv[i]*h20[1],sv[i]*(h11[0]-h20[0])]:[0,0,0]),0,0,0,0]);
   const [dx,dy,dv]=D,dx2=pm(dx,dx),dx3=pm(dx2,dx);
   let P=pa(pa(ps(dx,g[0]),ps(dy,g[1])),ps(dv,g[2]));
   P=pa(P,pa(ps(dx2,3*c*x+10*e*x**3),pa(ps(pm(dx,dy),w),ps(pm(dx,dv),v))));
   P=pa(P,ps(dx3,c+10*e*x*x));
   const P2=pm(P,P),P3=pm(P2,P);
   const O=[pa(pa(ps(P,t),ps(P2,-x*t)),ps(P3,-t*(1-3*x*x)/3)),pa(ps(dy,a),ps(pa(ps(dx,2*x),dx2),1-a)),pa(ps(dv,b),ps(pa(ps(dx,2*x),dx2),1-b))];
   const coeff=[0,1].map(k=>powers.map((_,j)=>O.reduce((s,p,i)=>s+l[i][k]*p[j],0)));
   // Enforce exact known center linearization, remove rounding residual.
   coeff[0][0]=coeff[1][0]=0;coeff[0][1]=coeff[1][2]=lam[0];coeff[0][2]=-lam[1];coeff[1][1]=lam[1];
   return coeff;
  }
  return {x,mu,r,lam,mod:Math.sqrt(p),lift,full,project,compile};
 }
 function step(C,u,v){const U=u*u,V=v*v,W=u*v,T=U*u,M=U*v,N=u*V,S=V*v;const evalp=c=>c[1]*u+c[2]*v+c[3]*U+c[4]*W+c[5]*V+c[6]*T+c[7]*M+c[8]*N+c[9]*S;return [evalp(C[0]),evalp(C[1])];}
 const output={protocol:{steps:240000,burn:200000,offsets:[.000025,.0001,.0004,-.0001],phases:[0,Math.PI/2]},models:{}};
 for(const [name,m] of Object.entries(models)){
  const xc=bis(x=>at(m,x).mod-1,.15,.2),critical=at(m,xc),cc=critical.compile(true),nc=critical.compile(false),oneStep=[];
  for(const radius of [.001,.002,.004,.008]){
   let corrected=0,naive=0;for(let j=0;j<64;j++){let u=radius*Math.cos(j*Math.PI/32),v=radius*Math.sin(j*Math.PI/32),target=critical.project(critical.full(critical.lift(u,v)));for(const [C,k] of [[cc,0],[nc,1]]){const pred=step(C,u,v),err=Math.hypot(pred[0]-target[0],pred[1]-target[1]);if(k===0)corrected=Math.max(corrected,err);else naive=Math.max(naive,err);}}oneStep.push({radius,corrected,naive});
  }
  const trajectories=[],families=[];
  for(const offset of output.protocol.offsets){const target=critical.mu+offset,x=bis(x=>at(m,x).mu-target,.15,.2),f=at(m,x),C=f.compile(true),N=f.compile(false);families.push({offset,x,mu:f.mu,lambda:f.lam,corrected:C,naive:N});
   for(const phase of output.protocol.phases)for(const [method,coeff] of [["full",null],["corrected",C],["naive",N]]){
    let u=.01*Math.cos(phase),v=.01*Math.sin(phase),Y=f.lift(u,v),sum=0,lo=Infinity,hi=0,count=0,escape=null;for(let t=0;t<240000;t++){if(method==="full"){Y=f.full(Y);[u,v]=f.project(Y);}else [u,v]=step(coeff,u,v);const R=Math.hypot(u,v);if(!Number.isFinite(R)||(method!=="full"&&R>.5)){escape=t+1;break;}if(t>=200000){sum+=R*R;lo=Math.min(lo,R);hi=Math.max(hi,R);count++;}}
    trajectories.push({offset,phase,method,escape,count,rms:count?Math.sqrt(sum/count):null,min:count?lo:null,max:count?hi:null});
   }
  }
  output.models[name]={critical:{x:xc,mu:critical.mu,lambda:critical.lam,corrected:cc,naive:nc},oneStep,families,trajectories};
 }
 return output;
}
function plot(out){
 const colors={full:"#0072b2",corrected:"#009e73",naive:"#d55e00"},X=i=>88+i*150,Y=y=>350-y*3000;
 const esc=s=>String(s);
 let body=`<rect width="680" height="450" fill="white"/><g font-family="sans-serif" fill="#20242b"><text x="34" y="26" font-size="18" font-weight="bold">Autonomous center radius: compiled cubic vs full map</text><text x="34" y="46" font-size="12">Teacher; RMS final 40,000 updates, two initial phases (overlaid)</text>`;
 for(let k=0;k<=10;k+=2){let y=k/100;body+=`<line x1="88" x2="538" y1="${Y(y)}" y2="${Y(y)}" stroke="#ddd"/><text x="78" y="${Y(y)+4}" text-anchor="end" font-size="11">${y.toFixed(2)}</text>`;}
 const offsets=[-.0001,.000025,.0001,.0004];offsets.forEach((v,i)=>body+=`<text x="${X(i)}" y="372" text-anchor="middle" font-size="11">${v}</text>`);
 for(const [method,color] of Object.entries(colors))for(const phase of [0,Math.PI/2]){const rows=offsets.map(o=>out.models.teacher.trajectories.find(r=>r.offset===o&&r.phase===phase&&r.method===method));body+=`<path d="${rows.map((r,i)=>r.rms===null?"":`${i?"L":"M"}${X(i)} ${Y(r.rms)}`).join(" ")}" stroke="${color}" stroke-width="2" fill="none" ${phase?'stroke-dasharray="4 3"':""}/>`;rows.forEach((r,i)=>{if(r.rms!==null)body+=`<circle cx="${X(i)}" cy="${Y(r.rms)}" r="3" fill="${color}"/>`;});}
 body+=`<text x="313" y="395" text-anchor="middle" font-size="13">Control parameter offset from secondary crossing</text><text transform="translate(20 200) rotate(-90)" font-size="12" text-anchor="middle">RMS center radius</text>`;
 Object.entries(colors).forEach(([m,c],i)=>body+=`<text x="${100+i*150}" y="420" fill="${c}" font-size="12">${esc(m)}</text>`);
 return `<svg xmlns="http://www.w3.org/2000/svg" width="680" height="450" viewBox="0 0 680 450">${body}</g></svg>\n`;
}
if(require.main===module){const fs=require('fs'),p=require('path'),o=run();fs.writeFileSync(p.join(__dirname,'results.json'),JSON.stringify(o,null,2)+'\n');fs.writeFileSync(p.join(__dirname,'summary.svg'),plot(o));}
module.exports={run,plot};
