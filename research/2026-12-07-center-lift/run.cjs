// Local center-manifold reduction. Node >=18, no dependencies.
function run(input, parent) {
 const Z=(r,i=0)=>[r,i], add=(a,b)=>Z(a[0]+b[0],a[1]+b[1]), neg=a=>Z(-a[0],-a[1]), sub=(a,b)=>add(a,neg(b)), mul=(a,b)=>Z(a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]), conj=a=>Z(a[0],-a[1]), abs=a=>Math.hypot(...a), scale=(a,s)=>Z(a[0]*s,a[1]*s), div=(a,b)=>scale(mul(a,conj(b)),1/(abs(b)**2)), sum=a=>a.reduce(add,Z(0)), dot=(a,b)=>sum(a.map((v,i)=>mul(v,b[i]))), va=(a,b)=>a.map((v,i)=>add(v,b[i])), vs=(a,s)=>a.map(v=>mul(v,s)), cv=a=>a.map(conj);
 function one(model,p){
  const [a,b]=model.poles,[alpha,c,,e,,,w,v]=model.w,{x,mu,q,l,r,lam}=p, qc=cv(q), lc=cv(l), t=1-x*x;
  const g=[Math.atanh(x)/x+2*c*x*x+4*e*x**4,x*w,x*v].map(k=>Z(k));
  const J=[[t*g[0][0],t*g[1][0],t*g[2][0]],[2*(1-a)*x,a,0],[2*(1-b)*x,0,b]];
  let s=[1,J[1][0]/(r-a),J[2][0]/(r-b)];s=s.map(k=>Z(k/Math.hypot(...s)));
  let m=[Z(1),Z(J[0][1]/(r-a)),Z(J[0][2]/(r-b))];const ms=dot(m,s);m=m.map(k=>div(k,ms));
  const dg=u=>dot(g,u), ddg=(u,h)=>sum([scale(mul(u[0],h[0]),6*c*x+20*e*x**3),scale(add(mul(u[0],h[1]),mul(u[1],h[0])),w),scale(add(mul(u[0],h[2]),mul(u[2],h[0])),v)]);
  const B=(u,h)=>[add(scale(mul(dg(u),dg(h)),-2*x*t),scale(ddg(u,h),t)),scale(mul(u[0],h[0]),2*(1-a)),scale(mul(u[0],h[0]),2*(1-b))];
  const C=(u,h,k)=>[sum([scale(mul(mul(dg(u),dg(h)),dg(k)),-2*t*(1-3*x*x)),scale(sum([mul(ddg(u,h),dg(k)),mul(ddg(u,k),dg(h)),mul(ddg(h,k),dg(u))]),-2*x*t),scale(mul(mul(u[0],h[0]),k[0]),t*(6*c+60*e*x*x))]),Z(0),Z(0)];
  const b11=B(q,qc),b20=B(q,q),lam2=mul(lam,lam);
  const h11=div(dot(m,b11),Z(1-r)),h20=div(dot(m,b20),sub(lam2,Z(r)));
  function centerResolve(k,d){return va(vs(q,div(dot(l,d),sub(k,lam))),vs(qc,div(dot(lc,d),sub(k,conj(lam)))));}
  const H11=centerResolve(Z(1),b11), H20=centerResolve(lam2,b20);
  const naive=scale(dot(l,va(C(q,q,qc),va(vs(B(q,H11),Z(2)),B(qc,H20)))),.5);
  const correction=add(mul(dot(l,B(q,s)),h11),scale(mul(dot(l,B(qc,s)),h20),.5));
  const lifted=add(naive,correction), d0=mul(conj(lam),naive)[0],d2=mul(conj(lam),lifted)[0];
  function graph(z){return (mul(h20,mul(z,z))[0]+h11[0]*abs(z)**2);}
  function lift(z,h){return va(va(vs(q,z),vs(qc,conj(z))),vs(s,Z(h))).map(v=>v[0]);}
  function F(y){let [X,Y,V]=[x+y[0],x*x+y[1],x*x+y[2]];return [Math.tanh((alpha+mu)*X+c*X**3+e*X**5+X*(w*Y+v*V))-x,a*Y+(1-a)*X*X-x*x,b*V+(1-b)*X*X-x*x].map(k=>Z(k));}
  const points=[];
  const rows=[.001,.002,.004,.008].map(radius=>{
    let maxDefect=0,maxDelta=0,maxGraph=0,maxZeroDefect=0;
    for(let j=0;j<64;j++){let z=Z(radius*Math.cos(2*Math.PI*j/64),radius*Math.sin(2*Math.PI*j/64)),h=graph(z),f=F(lift(z,h)),f0=F(lift(z,0)),proj=dot(l,f),proj0=dot(l,f0),defect=abs(sub(dot(m,f),Z(graph(proj)))),delta=abs(sub(proj,proj0)),zeroDefect=abs(dot(m,f0));maxDefect=Math.max(maxDefect,defect);maxDelta=Math.max(maxDelta,delta);maxGraph=Math.max(maxGraph,Math.abs(h));maxZeroDefect=Math.max(maxZeroDefect,zeroDefect);points.push({radius,j,defect,delta,zeroDefect,h});}
    return {radius,maxDefect,maxDelta,maxGraph,maxZeroDefect};
  });
  const slopes=key=>rows.slice(1).map((v,i)=>Math.log2(v[key]/rows[i][key]));
  return {x,mu,r,lam,dFull:p.d,dNaive:d0,dLift:d2,deltaD:d2-d0,absoluteError:Math.abs(d2-p.d),h11,h20,correction,basisResidual:Math.max(abs(dot(l,s)),abs(dot(m,q)),abs(sub(dot(m,s),Z(1))),abs(sub(dot(l,q),Z(1)))),smallDivisors:[1-r,abs(sub(lam2,Z(r)))],rows,slopes:{defect:slopes("maxDefect"),delta:slopes("maxDelta"),zeroDefect:slopes("maxZeroDefect")},points};
 }
 return Object.fromEntries(Object.entries(input).map(([name,m])=>[name,one(m,parent[name])]));
}
function plot(out){
 const X=r=>95+Math.log2(r/.001)*160,Y=v=>330-50*(Math.log10(v)+9);
 const colors={maxDefect:"#0072b2",maxDelta:"#d55e00",maxZeroDefect:"#009e73"};
 const paths=Object.entries(colors).map(([key,col])=>'<path d="'+out.teacher.rows.map((r,i)=>(i?'L':'M')+X(r.radius)+' '+Y(r[key])).join(' ')+'" fill="none" stroke="'+col+'" stroke-width="2.5"/>'+out.teacher.rows.map(r=>'<circle cx="'+X(r.radius)+'" cy="'+Y(r[key])+'" r="3.5" fill="'+col+'"/>').join('')).join('');
 const ticks=Array.from({length:6},(_,i)=>{let n=i-9,y=Y(10**n);return '<line x1="95" x2="575" y1="'+y+'" y2="'+y+'" stroke="#ddd"/><text x="84" y="'+(y+4)+'" text-anchor="end" font-size="11">10^'+n+'</text>';}).join('');
 return '<svg xmlns="http://www.w3.org/2000/svg" width="660" height="445" viewBox="0 0 660 445"><rect width="660" height="445" fill="white"/><g font-family="sans-serif" fill="#20242b"><text x="30" y="25" font-size="17" font-weight="bold">Local reduction: quadratic lift restores cubic dynamics</text>'+ticks+paths+out.teacher.rows.map(r=>'<text x="'+X(r.radius)+'" y="350" font-size="11" text-anchor="middle">'+r.radius+'</text>').join('')+'<text x="335" y="372" font-size="13" text-anchor="middle">Center-coordinate radius</text><text x="24" y="177" font-size="12" transform="rotate(-90 24 177)" text-anchor="middle">Maximum absolute error (log scale)</text><text x="30" y="396" fill="#0072b2" font-size="12">Lifted graph defect</text><text x="205" y="396" fill="#d55e00" font-size="12">Center-map correction</text><text x="400" y="396" fill="#009e73" font-size="12">Zero-lift graph defect</text><text x="30" y="421" font-size="11">Teacher at secondary crossing; 64 angles per radius; constructed model.</text></g></svg>\n';
}
if(require.main===module){const fs=require("fs"),p=require("path"),parent=require("../2026-12-07-secondary-normal-form/normal-form.cjs"),out=run(parent.input,parent.run(parent.input));fs.writeFileSync(p.join(__dirname,"results.json"),JSON.stringify(out,null,2)+"\n");fs.writeFileSync(p.join(__dirname,"summary.svg"),plot(out));}
module.exports={run,plot};
