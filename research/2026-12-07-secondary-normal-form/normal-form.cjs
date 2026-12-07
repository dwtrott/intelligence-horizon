// Exploratory normal-form calculation; no external dependencies.
function run(input){
 const z=(a,b=0)=>[a,b],add=(a,b)=>z(a[0]+b[0],a[1]+b[1]),neg=a=>z(-a[0],-a[1]),sub=(a,b)=>add(a,neg(b)),mul=(a,b)=>z(a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]),abs=a=>Math.hypot(...a),conj=a=>z(a[0],-a[1]),scale=(a,b)=>mul(a,z(b)),div=(a,b)=>scale(mul(a,conj(b)),1/(abs(b)**2)),sum=a=>a.reduce(add,z(0)),dot=(a,b)=>sum(a.map((v,i)=>mul(v,b[i]))),vadd=(a,b)=>a.map((v,i)=>add(v,b[i])),vs=(a,s)=>a.map(v=>scale(v,s));
 function solve(M,v){let A=M.map((r,i)=>[...r,v[i]]);for(let j=0;j<3;j++){let k=j;for(let i=j+1;i<3;i++)if(abs(A[i][j])>abs(A[k][j]))k=i;[A[j],A[k]]=[A[k],A[j]];let p=A[j][j];A[j]=A[j].map(v=>div(v,p));for(let i=0;i<3;i++)if(i!==j){let p=A[i][j];A[i]=A[i].map((v,k)=>sub(v,mul(p,A[j][k])));}}return A.map(r=>r[3]);}
 function bis(f,l,r){let fl=f(l);if(fl*f(r)>0)throw Error("unbracketed");for(let i=0;i<65;i++){let m=(l+r)/2;if(f(m)*fl>0)l=m;else r=m;}return(l+r)/2;}
 function model(m){
  const [a,b]=m.poles,[alpha,c,,e,,,w,v]=m.w;
  function at(x){
   const mu=Math.atanh(x)/x-alpha-(c+w+v)*x*x-e*x**4,t=1-x*x,
   grad=[Math.atanh(x)/x+2*c*x*x+4*e*x**4,x*w,x*v],
   J=[[t*grad[0],t*grad[1],t*grad[2]],[2*(1-a)*x,a,0],[2*(1-b)*x,0,b]];
   const [[A,B,C],[D],[E]]=J;
   const poly=r=>(r-A)*(r-a)*(r-b)-B*D*(r-b)-C*E*(r-a);
   const r=bis(poly,0,.8),s=A+a+b-r,prod=(A*a*b-B*D*b-C*E*a)/r,disc=s*s-4*prod;
   if(disc>=0)throw Error("not complex");
   const lam=z(s/2,Math.sqrt(-disc)/2);
   return {x,mu,J,grad,r,lam,mod:Math.sqrt(prod),scalarDerivative:t*(Math.atanh(x)/x+2*(c+w+v)*x*x+4*e*x**4)};
  }
  const x=bis(x=>at(x).mod-1,.15,.2),f=at(x),{mu,J,grad,r,lam}=f,t=1-x*x,t2=-2*x*t,t3=-2*t*(1-3*x*x),g=grad.map(v=>z(v)),gxx=6*c*x+20*e*x**3,gxxx=6*c+60*e*x*x;
  const dg=u=>dot(g,u),ddg=(u,vv)=>sum([scale(mul(u[0],vv[0]),gxx),scale(add(mul(u[0],vv[1]),mul(u[1],vv[0])),w),scale(add(mul(u[0],vv[2]),mul(u[2],vv[0])),v)]);
  const B=(u,vv)=>[add(scale(mul(dg(u),dg(vv)),t2),scale(ddg(u,vv),t)),scale(mul(u[0],vv[0]),2*(1-a)),scale(mul(u[0],vv[0]),2*(1-b))];
  const C=(u,vv,h)=>[sum([scale(mul(mul(dg(u),dg(vv)),dg(h)),t3),scale(sum([mul(ddg(u,vv),dg(h)),mul(ddg(u,h),dg(vv)),mul(ddg(vv,h),dg(u))]),t2),scale(mul(mul(u[0],vv[0]),h[0]),t*gxxx)]),z(0),z(0)];
  let q=[z(1),div(z(J[1][0]),sub(lam,z(a))),div(z(J[2][0]),sub(lam,z(b)))];q=vs(q,1/Math.hypot(...q.map(abs)));
  let l=[z(1),div(z(J[0][1]),sub(lam,z(a))),div(z(J[0][2]),sub(lam,z(b)))];let n=dot(l,q);l=l.map(v=>div(v,n));
  const qc=q.map(conj),mat=k=>J.map((row,i)=>row.map((v,j)=>sub(i===j?k:z(0),z(v))));
  const h11=solve(mat(z(1)),B(q,qc)),h20=solve(mat(mul(lam,lam)),B(q,q));
  const coeff=scale(dot(l,vadd(C(q,q,qc),vadd(vs(B(q,h11),2),B(qc,h20)))),.5);
  const d=mul(conj(lam),coeff)[0];
  const slopes=[1e-4,1e-5,1e-6].map(h=>{const f1=at(x+h),f0=at(x-h);return(f1.mod-f0.mod)/(f1.mu-f0.mu);});
  let pow=z(1);const nonres=Array.from({length:4},()=>{pow=mul(pow,lam);return abs(sub(pow,z(1)));});
  const rightResidual=Math.max(...J.map((row,i)=>abs(sub(dot(row.map(v=>z(v)),q),mul(lam,q[i])))));
  const leftResidual=Math.max(...J.map((row,i)=>abs(sub(dot(J.map(r=>z(r[i])),l),mul(lam,l[i])))));
  const solveResidual=(M,u,v)=>Math.max(...M.map((row,i)=>abs(sub(dot(row,u),v[i]))));
  const samples=Array.from({length:81},(_,i)=>at(.15+i*.05/80)).map(({mu,mod,scalarDerivative})=>({mu,mod,scalarDerivative}));
  return {x,mu,r,lam,d,coeff,q,l,slopes,nonres,rightResidual,leftResidual,normalizationResidual:abs(sub(dot(l,q),z(1))),solveResiduals:[solveResidual(mat(z(1)),h11,B(q,qc)),solveResidual(mat(mul(lam,lam)),h20,B(q,q))],scalarDerivative:f.scalarDerivative,samples};
 }
 return Object.fromEntries(Object.entries(input).map(([k,m])=>[k,model(m)]));
}
function plot(out){
 const X=x=>75+(x-.008)*480/.009,Y=y=>315-(y-.97)*260/.045;
 const path=(samples,key)=>samples.map((r,i)=>(i?"L":"M")+X(r.mu).toFixed(3)+" "+Y(r[key]).toFixed(3)).join(" ");
 return `<svg xmlns="http://www.w3.org/2000/svg" width="650" height="420" viewBox="0 0 650 420"><rect width="650" height="420" fill="white"/><g font-family="sans-serif" fill="#20242b"><text x="75" y="26" font-size="17" font-weight="bold">Secondary stability: recurrent vs instantaneous closure</text><defs><clipPath id="plot"><rect x="75" y="55" width="480" height="260"/></clipPath></defs>${[.97,.98,.99,1,1.01].map(v=>`<line x1="75" x2="555" y1="${Y(v)}" y2="${Y(v)}" stroke="${v===1?"#555":"#ddd"}" stroke-dasharray="${v===1?"5 4":"none"}"/><text x="66" y="${Y(v)+4}" text-anchor="end" font-size="11">${v.toFixed(2)}</text>`).join("")}${[.008,.01,.012,.014,.016].map(v=>`<text x="${X(v)}" y="334" text-anchor="middle" font-size="11">${v.toFixed(3)}</text>`).join("")}<g clip-path="url(#plot)"><path d="${path(out.teacher.samples,"mod")}" fill="none" stroke="#0072b2" stroke-width="2.6"/><path d="${path(out.learned.samples,"mod")}" fill="none" stroke="#d55e00" stroke-width="2" stroke-dasharray="5 3"/><path d="${path(out.teacher.samples,"scalarDerivative")}" fill="none" stroke="#009e73" stroke-width="2.2"/></g><text x="315" y="355" text-anchor="middle" font-size="13">Control parameter μ</text><text transform="translate(22 185) rotate(-90)" text-anchor="middle" font-size="12">Multiplier modulus</text><text x="75" y="380" font-size="11" fill="#0072b2">Teacher recurrent</text><text x="220" y="380" font-size="11" fill="#d55e00">Learned recurrent</text><text x="365" y="380" font-size="11" fill="#009e73">Teacher instantaneous</text><text x="75" y="402" font-size="11">Computed equilibria; not empirical LLM measurements.</text></g></svg>\n`;
}
const input={
  "teacher": {
    "poles": [
      0.737,
      0.963
    ],
    "w": [
      1,
      0.3333333333333333,
      0.4,
      0,
      0,
      0,
      0.8,
      -1.2
    ]
  },
  "learned": {
    "poles": [
      0.737,
      0.963
    ],
    "taps": 0,
    "w": [
      0.9996524136627343,
      0.3342345612996507,
      0.4003234636333393,
      -0.0010771231488271027,
      -0.0001893097017850627,
      -0.00033160017397072285,
      0.7999992576383572,
      -1.1991690684233256
    ],
    "loss": 0.0000030745374581063654
  }
};
if(require.main===module){const fs=require("fs"),p=require("path"),out=run(input);fs.writeFileSync(p.join(__dirname,"results.json"),JSON.stringify(out,null,2)+"\n");fs.writeFileSync(p.join(__dirname,"summary.svg"),plot(out));}
module.exports={run,plot,input};
