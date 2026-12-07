function run(radius,halfwidth){
 const S=10n**24n, floor=(a,b)=>{if(b<0n){a=-a;b=-b}let q=a/b;return a<0n&&a%b!==0n?q-1n:q},ceil=(a,b)=>-floor(-a,b),min=a=>a.reduce((x,y)=>x<y?x:y),max=a=>a.reduce((x,y)=>x>y?x:y);
 const I=s=>{if(Array.isArray(s))return s;let t=String(s),sg=t[0]==="-"?-1n:1n;if(sg<0n)t=t.slice(1);let [a,b=""]=t.split(".");if(b.length>24)throw Error("precision");let n=sg*(BigInt(a||"0")*S+BigInt(b.padEnd(24,"0")));return [n,n]},add=(a,b)=>[a[0]+b[0],a[1]+b[1]],neg=a=>[-a[1],-a[0]],sub=(a,b)=>add(a,neg(b)),mul=(a,b)=>{let p=a.flatMap(x=>b.map(y=>x*y));return[floor(min(p),S),ceil(max(p),S)]},div=(a,b)=>{if(b[0]<=0n&&b[1]>=0n)throw Error("zero denominator");let l=a.flatMap(x=>b.map(y=>floor(x*S,y))),h=a.flatMap(x=>b.map(y=>ceil(x*S,y)));return[min(l),max(h)]},pow=(a,n)=>{let r=I(1);while(n--)r=mul(r,a);return r},sq=a=>a[0]>=0n?mul(a,a):a[1]<=0n?mul(neg(a),neg(a)):[0n,ceil(max([a[0]*a[0],a[1]*a[1]]),S)],sum=a=>a.reduce(add,I(0)),scale=(a,k)=>mul(a,I(k));
 const isqrt=n=>{if(n<0n)throw Error("negative sqrt");if(n<2n)return n;let x=1n<<BigInt(Math.ceil(n.toString(2).length/2));while(true){let y=(x+n/x)/2n;if(y>=x)return x;x=y}},sqrt=a=>{let l=isqrt(a[0]*S),u=isqrt(a[1]*S);return[l,u*u===a[1]*S?u:u+1n]};
 const D=(v,d=I(0))=>({v,d}),da=(a,b)=>D(add(a.v,b.v),add(a.d,b.d)),dn=a=>D(neg(a.v),neg(a.d)),ds=(a,b)=>da(a,dn(b)),dm=(a,b)=>D(mul(a.v,b.v),add(mul(a.d,b.v),mul(a.v,b.d))),dc=a=>D(a),dp=(a,n)=>{let r=dc(I(1));while(n--)r=dm(r,a);return r};
 function atanhRatio(x){let v=I(0),d=I(0);const N=18;for(let k=0;k<N;k++){v=add(v,div(pow(x,2*k),I(2*k+1)));if(k)d=add(d,div(scale(pow(x,2*k-1),2*k),I(2*k+1)))}let tail=div(pow(x,2*N),sub(I(1),sq(x))),dtail=div(pow(x,2*N-1),sub(I(1),sq(x)));return D(add(v,[0n,tail[1]]),add(d,[0n,dtail[1]]))}
 const models={teacher:{a:"0.737",b:"0.963",alpha:"1",c:div(I(1),I(3)),e:"0",w:"0.8",v:"-1.2",lo:"0.16678479372",hi:"0.16678479373"},learned:{a:"0.737",b:"0.963",alpha:"0.9996524136627343",c:I("0.3342345612996507"),e:"-0.0010771231488271027",w:"0.7999992576383572",v:"-1.1991690684233256",lo:"0.16668078531",hi:"0.16668078532"}};
 function at(m,x){let a=dc(I(m.a)),b=dc(I(m.b)),w=dc(I(m.w)),v=dc(I(m.v)),c=dc(m.c),e=dc(I(m.e)),one=dc(I(1)),two=dc(I(2)),four=dc(I(4)),X=D(x,I(1)),x2=dp(X,2),x4=dp(X,4),R=atanhRatio(x),T=ds(one,x2),g=da(da(R,dm(dm(two,c),x2)),dm(dm(four,e),x4)),A=dm(T,g),B=dm(dm(T,X),w),C=dm(dm(T,X),v),E=dm(dm(two,ds(one,a)),X),F=dm(dm(two,ds(one,b)),X),s=da(da(A,a),b),t=ds(ds(da(da(dm(A,a),dm(A,b)),dm(a,b)),dm(B,E)),dm(C,F)),q=ds(ds(dm(dm(A,a),b),dm(dm(B,E),b)),dm(dm(C,F),a)),K=da(dm(dm(B,E),b),dm(dm(C,F),a)),q0=dm(dm(A,a),b),J=ds(da(da(dm(dm(ds(one,dm(a,b)),ds(one,dm(A,a))),ds(one,dm(A,b))),da(dm(B,E),dm(C,F))),dm(ds(dm(two,q0),s),K)),dp(K,2)),mu=ds(ds(ds(R,dc(I(m.alpha))),dm(da(da(c,w),v),x2)),dm(e,x4)),scalar=dm(T,da(da(R,dm(dm(two,da(da(c,w),v)),x2)),dm(dm(four,e),x4)));return {J,mu,s,t,q,A:A.v,B:B.v,C:C.v,E:E.v,F:F.v,g:g.v,T:T.v,scalar:scalar.v}}
 // Complex intervals; no floating point used in certificate.
 const Z=(r,i=I(0))=>[r,i],za=(a,b)=>Z(add(a[0],b[0]),add(a[1],b[1])),zn=a=>Z(neg(a[0]),neg(a[1])),zs=(a,b)=>za(a,zn(b)),zc=a=>Z(a[0],neg(a[1])),zm=(a,b)=>Z(sub(mul(a[0],b[0]),mul(a[1],b[1])),add(mul(a[0],b[1]),mul(a[1],b[0]))),zd=(a,b)=>{let p=zm(a,zc(b)),n=add(sq(b[0]),sq(b[1]));return Z(div(p[0],n),div(p[1],n))},zr=(a,r)=>Z(mul(a[0],r),mul(a[1],r)),zsum=a=>a.reduce(za,Z(I(0))),dot=(a,b)=>zsum(a.map((v,i)=>zm(v,b[i]))),va=(a,b)=>a.map((v,i)=>za(v,b[i])),vr=(a,r)=>a.map(v=>zr(v,r));
 const fmt=n=>{let sign=n<0n?"-":"";if(n<0n)n=-n;return sign+(n/S).toString()+"."+(n%S).toString().padStart(24,"0")},out=a=>a.map(fmt);
 const inflate=(a)=>[a[0]-I(radius)[0],a[1]+I(radius)[1]];
 for(const m of Object.values(models)){for(const k of ['a','b','alpha','e','w','v'])m[k]=inflate(I(m[k]));m.c=inflate(m.c);const mid=(I(m.lo)[0]+I(m.hi)[1])/2n;m.lo=[mid-I(halfwidth)[0],mid-I(halfwidth)[0]];m.hi=[mid+I(halfwidth)[0],mid+I(halfwidth)[0]];}
 let results={};
 for(let [name,m] of Object.entries(models)){
  let x=[I(m.lo)[0],I(m.hi)[1]],L=at(m,I(m.lo)),H=at(m,I(m.hi)),r=at(m,x),real=div(sub(r.s.v,r.q.v),I(2)); let imag=null,d=null,normalFormError=null; try {imag=sqrt(sub(I(1),sq(real)));let lam=Z(real,imag);
  let a=I(m.a),b=I(m.b),w=I(m.w),v=I(m.v),e=I(m.e),T=r.T;
  // q eigenvector uses first component 1; radial coefficient sign invariant to positive scaling.
  let q=[Z(I(1)),zd(Z(r.E),zs(lam,Z(a))),zd(Z(r.F),zs(lam,Z(b)))],l=[Z(I(1)),zd(Z(r.B),zs(lam,Z(a))),zd(Z(r.C),zs(lam,Z(b)))];let n=dot(l,q);l=l.map(z=>zd(z,n));
  let qb=q.map(zc),g=[Z(r.g),Z(mul(x,w)),Z(mul(x,v))],gxx=add(scale(mul(m.c,x),6),scale(mul(e,pow(x,3)),20)),gxxx=add(scale(m.c,6),scale(mul(e,sq(x)),60)),t2=scale(mul(x,T),-2),t3=scale(mul(T,sub(I(1),scale(sq(x),3))),-2);
  const dg=u=>dot(g,u),ddg=(u,h)=>zsum([zr(zm(u[0],h[0]),gxx),zr(za(zm(u[0],h[1]),zm(u[1],h[0])),w),zr(za(zm(u[0],h[2]),zm(u[2],h[0])),v)]);
  const B=(u,h)=>[za(zr(zm(dg(u),dg(h)),t2),zr(ddg(u,h),T)),zr(zm(u[0],h[0]),scale(sub(I(1),a),2)),zr(zm(u[0],h[0]),scale(sub(I(1),b),2))];
  const C=(u,h,k)=>[zsum([zr(zm(zm(dg(u),dg(h)),dg(k)),t3),zr(zsum([zm(ddg(u,h),dg(k)),zm(ddg(u,k),dg(h)),zm(ddg(h,k),dg(u))]),t2),zr(zm(zm(u[0],h[0]),k[0]),mul(T,gxxx))]),Z(I(0)),Z(I(0))];
  function solve(k,f){let da=zs(k,Z(a)),db=zs(k,Z(b)),den=zs(zs(zs(k,Z(r.A)),zd(Z(mul(r.B,r.E)),da)),zd(Z(mul(r.C,r.F)),db)),u=zd(zsum([f[0],zd(zm(Z(r.B),f[1]),da),zd(zm(Z(r.C),f[2]),db)]),den);return[u,zd(za(f[1],zm(Z(r.E),u)),da),zd(za(f[2],zm(Z(r.F),u)),db)]}
  let h11=solve(Z(I(1)),B(q,qb)),h20=solve(zm(lam,lam),B(q,q)),dRaw=zr(zm(zc(lam),dot(l,va(C(q,q,qb),va(vr(B(q,h11),I(2)),B(qb,h20))))),I("0.5"))[0],norm2=sum(q.flatMap(z=>[sq(z[0]),sq(z[1])]));d=div(dRaw,norm2);}catch(err){normalFormError=String(err)}
  let checks={leftPositive:L.J.v[0]>0n,rightNegative:H.J.v[1]<0n,strictDerivative:r.J.d[1]<0n,stableThird:r.q.v[0]>0n&&r.q.v[1]<S,nonresonant:real[0]>0n&&real[1]<S,positiveMuSlope:r.mu.d[0]>0n,negativeLyapunov:d!==null&&d[1]<0n,stableScalar:r.scalar[0]>-S&&r.scalar[1]<S};
  let samples=[];
  results[name]={bracket:out(x),left:out(L.J.v),right:out(H.J.v),derivative:out(r.J.d),mu:out(r.mu.v),muDerivative:out(r.mu.d),third:out(r.q.v),pairReal:out(real),pairImag:imag?out(imag):null,lyapunov:d?out(d):null,normalFormError,scalar:out(r.scalar),checks,samples};
 }
 return results;
}

function experiment(){
 const radii=["0.0000000001","0.000000001","0.00000001","0.00000003","0.0000001","0.000001","0.00001","0.0001"];
 return radii.map(radius=>{const halfwidth=(Number(radius)*30).toFixed(15);const models=run(radius,halfwidth);for(const m of Object.values(models)){m.spectral=Object.entries(m.checks).filter(([k])=>k!=="negativeLyapunov"&&k!=="stableScalar").every(([,v])=>v);m.full=Object.values(m.checks).every(Boolean)}return {radius,halfwidth,models}});
}
function plot(rows){
 const X=i=>135+i*76;
 let svg='<svg xmlns="http://www.w3.org/2000/svg" width="780" height="380" viewBox="0 0 780 380"><rect width="780" height="380" fill="white"/><g font-family="sans-serif" fill="#222"><text x="28" y="28" font-size="19" font-weight="bold">Uniform parameter-box certificates</text><text x="28" y="49" font-size="12">Exact interval checks across seven independent coefficient perturbations</text>';
 for(const [j,name] of ["teacher","learned"].entries())for(const [k,metric] of ["spectral","full"].entries()){
 const y=84+j*112+k*38;svg+='<text x="10" y="'+(y+18)+'" font-size="11">'+name+' '+metric+'</text>';
 rows.forEach((r,i)=>{let pass=r.models[name][metric];svg+='<rect x="'+X(i)+'" y="'+y+'" width="67" height="29" rx="3" fill="'+(pass?"#0072b2":"#e6e6e6")+'"/><text x="'+(X(i)+33.5)+'" y="'+(y+19)+'" font-size="10" text-anchor="middle" fill="'+(pass?"white":"#555")+'">'+(pass?"certified":"open")+'</text>'});
 }
 rows.forEach((r,i)=>{svg+='<text x="'+(X(i)+33.5)+'" y="280" font-size="11" text-anchor="middle">'+Number(r.radius).toExponential(0)+'</text>'});
 return svg+'<text x="440" y="305" font-size="12" text-anchor="middle">Absolute coefficient-box radius</text><text x="28" y="338" font-size="12">Open = not certified by this enclosure; not evidence of failure of the dynamics.</text><text x="28" y="358" font-size="12">Constructed models only; boxes are not confidence regions.</text></g></svg>\n';
}
module.exports={run,experiment,plot};
if(require.main===module){const fs=require("node:fs");const rows=experiment();fs.writeFileSync(__dirname+"/results.json",JSON.stringify(rows,null,2)+"\n");fs.writeFileSync(__dirname+"/summary.svg",plot(rows));}
