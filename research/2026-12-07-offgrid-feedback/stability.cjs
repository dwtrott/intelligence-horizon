// Post hoc follow-up to the unforced oscillatory transient. Not part of frozen forecast protocol.
function stability(a){
 const bisect=(f,l,r)=>{let fl=f(l);if(fl*f(r)>0)throw Error("unbracketed");for(let i=0;i<70;i++){let m=(l+r)/2;if(f(m)*fl>0)l=m;else r=m}return(l+r)/2};
 const teacher={poles:[.737,.963],w:[1,1/3,.4,0,0,0,.8,-1.2]},learned=a.syn.models.two;
 function branch(m,mu){let [p,q]=m.poles,[alpha,c,,e,,,w,v]=m.w,x=bisect(x=>Math.atanh(x)/x-alpha-(c+w+v)*x*x-e*x**4-mu,1e-6,.999),A=(1-x*x)*(alpha+mu+(3*c+w+v)*x*x+5*e*x**4),B=(1-x*x)*x*w,C=(1-x*x)*x*v,D=2*(1-p)*x,E=2*(1-q)*x;
  const poly=z=>(z-A)*(z-p)*(z-q)-B*D*(z-q)-C*E*(z-p),r=bisect(poly,0,.8),s=A+p+q-r,prod=(A*p*q-B*D*q-C*E*p)/r,disc=s*s-4*prod,mod=disc<0?Math.sqrt(prod):Math.max(Math.abs((s+Math.sqrt(disc))/2),Math.abs((s-Math.sqrt(disc))/2));
  return {mu,x,r,otherSum:s,otherProduct:prod,disc,pairMod:mod,spectralRadius:Math.max(Math.abs(r),mod),residual:Math.abs(poly(r))};
 }
 return Object.fromEntries([["teacher",teacher],["learned",learned]].map(([k,m])=>{let cross=bisect(mu=>branch(m,mu).pairMod-1,.01,.02),r=branch(m,cross);return[k,{originThreshold:1-m.w[0],cubic:m.w[1]-1/3+m.w[6]+m.w[7],cross:r,samples:[.005,.01,.02,.04,.06].map(mu=>branch(m,mu))}]}));
}
module.exports={stability};