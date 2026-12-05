function run(){
 const A=.6, alphas=[0,.1,1/3,.6], etas=[0,1e-7,1e-5,1e-3], hs=[.1,.2,.3,.4], qs=[.025,.05,.1,.2], Ls=[4,8,12,16];
 const designs=[], selected=[], tests={count:0,intervalFailures:0,kernelBoundFailures:0,maxKernelExcess:0};
 for(const eta of etas){
  for(const h of hs)for(const q of qs)for(const L of Ls){
   const d=h**4/9+q*q*(1+A*h*h/2)**2, tail=A*2**(-L), e=2*L*eta/(q*h*h), bias=A*d+tail, width=2*e+bias;
   designs.push({eta,h,q,L,d,tail,e,bias,width});
  }
  const d=designs.filter(z=>z.eta===eta).sort((a,b)=>a.width-b.width)[0];
  const cases=[];
  for(const alpha of alphas){
   let y=Math.tanh(d.h*d.h/2), sum=0;const kernel=[];
   for(let l=0;l<d.L;l++){
    const response=Math.tanh(d.q*(1+alpha*y)), control=Math.tanh(d.q), estimate=(response-control)/(d.q*d.h*d.h), truth=alpha*2**(-l-1);
    kernel.push({l,y,response,control,estimate,truth});
    sum+=estimate;y=Math.tanh(y/2);
   }
   const intervals=[-1,0,1].map(sign=>{
    const observed=sum+sign*d.e;
    const lower=Math.max(0,observed-d.e),upper=Math.min(A,observed+d.e+d.bias);
    return {sign,observed,lower,upper,bLower:lower-1/3,bUpper:upper-1/3,classification:lower>1/3?"subcritical":upper<1/3?"supercritical":"unresolved"};
   });
   cases.push({alpha,trueB:alpha-1/3,sum,kernel,intervals});
  }
  selected.push({design:d,cases});
 }
 for(const d of designs)for(const alpha of alphas){
  let y=Math.tanh(d.h*d.h/2),sum=0;
  for(let l=0;l<d.L;l++){
   const est=(Math.tanh(d.q*(1+alpha*y))-Math.tanh(d.q))/(d.q*d.h*d.h), k=alpha*2**(-l-1);
   const excess=Math.max(0,est-k,k*(1-d.d)-est);
   tests.maxKernelExcess=Math.max(tests.maxKernelExcess,excess);
   if(excess>1e-12)tests.kernelBoundFailures++;
   sum+=est;y=Math.tanh(y/2);
  }
  for(const s of [-1,0,1]){tests.count++;const z=sum+s*d.e;if(alpha<Math.max(0,z-d.e)-1e-12||alpha>Math.min(A,z+d.e+d.bias)+1e-12)tests.intervalFailures++;}
 }
 return {A,designs,selected,tests};
}
function plot(r){
 const w=840,h=500,x=v=>110+(v+1/3)/.6*670;
 let s=`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#202124"><text x="24" y="28" font-size="20" font-weight="bold">Can pulse measurements identify the critical cubic sign?</text><text x="24" y="49" font-size="12">Synthetic bounded map; worst-case error intervals, zero realized measurement error</text>`;
 for(const t of [-.3,-.2,-.1,0,.1,.2])s+=`<path d="M${x(t)} 72V450" stroke="${t===0?'#333':'#ddd'}" ${t===0?'stroke-dasharray="5 4"':''}/><text x="${x(t)}" y="470" text-anchor="middle" font-size="12">${t.toFixed(1)}</text>`;
 r.selected.forEach((sel,i)=>{
  const base=83+i*94;
  s+=`<text x="10" y="${base+32}" font-size="12">η=${sel.design.eta.toExponential(0)}</text>`;
  sel.cases.forEach((c,j)=>{const y=base+j*18,z=c.intervals[1],col=z.classification==="unresolved"?"#777":z.classification==="supercritical"?"#0072B2":"#D55E00";s+=`<path d="M${x(z.bLower)} ${y}H${x(z.bUpper)} M${x(z.bLower)} ${y-4}v8 M${x(z.bUpper)} ${y-4}v8" stroke="${col}" stroke-width="2"/><circle cx="${x(c.trueB)}" cy="${y}" r="3.5" fill="${col}"/>`;});
 });
 return s+`<text x="445" y="493" text-anchor="middle" font-size="13">Effective cubic coefficient b (dots: exact truth)</text></g></svg>`;
}
const result=run(); if(result.tests.intervalFailures||result.tests.kernelBoundFailures)throw Error("verification failed");
import {writeFileSync} from "node:fs";
writeFileSync(new URL("results.json",import.meta.url),JSON.stringify(result,null,2)+"\n");
writeFileSync(new URL("pulse.svg",import.meta.url),plot(result)+"\n");
