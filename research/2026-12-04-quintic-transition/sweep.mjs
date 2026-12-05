import fs from 'node:fs';
function calculate(){
 const bisect=(f,l,h)=>{if(f(l)>0||f(h)<0)throw Error("bad bracket");for(let i=0;i<100;i++){const m=(l+h)/2;if(f(m)<0)l=m;else h=m}return(l+h)/2};
 const beta=.5,gamma=.5;
 const y=s=>s===0?0:bisect(z=>Math.atanh(z)-beta*z-gamma*s,0,s);
 // Use a series for atanh(sqrt(s))/sqrt(s)-1 to avoid cancellation.
 function a(s){if(s<.05){let t=s,v=0;for(let j=1;j<=24;j++){v+=t/(2*j+1);t*=s}return v}return Math.atanh(Math.sqrt(s))/Math.sqrt(s)-1}
 function ap(s){if(s<.05){let t=1,v=0;for(let j=1;j<=24;j++){v+=j*t/(2*j+1);t*=s}return v}return (1/(1-s)-Math.atanh(Math.sqrt(s))/Math.sqrt(s))/(2*s)}
 const curve=(s,b)=>a(s)-(1/3+b)*y(s);
 const derivative=(s,b)=>ap(s)-(1/3+b)*gamma/(1/(1-y(s)**2)-beta);
 function row(s,b){const x=Math.sqrt(s),z=y(s),mu=curve(s,b),alpha=1/3+b;
 const j11=(1-s)*(1+mu+alpha*z),j12=(1-s)*alpha*x,j21=(1-z*z)*2*gamma*x,j22=(1-z*z)*beta;
 const d=Math.hypot(j11-j22,2*Math.sqrt(j12*j21)),l1=(j11+j22+d)/2,l2=(j11+j22-d)/2;
 const residual=Math.max(Math.abs(Math.tanh((1+mu)*x+alpha*x*z)-x),Math.abs(Math.tanh(beta*z+gamma*s)-z));
 return {b,s,x,y:z,mu,slope:derivative(s,b),lambda1:l1,lambda2:l2,residual}}
 const folds=[],critical=[],curves=[];
 for(const b of [.0001,.0003,.001,.003,.01,.03,.1,.2]){
 const s=bisect(z=>derivative(z,b),0,.99), f=row(s,b), zero=row(bisect(z=>curve(z,b),s,.99),b);
 const mid=f.mu/2, lower=row(bisect(z=>mid-curve(z,b),0,s),b),upper=row(bisect(z=>curve(z,b)-mid,s,.99),b);
 folds.push({b,fold:f,zero,lower,upper,fold_mu_ratio:f.mu/(-1.25*b*b),fold_s_ratio:s/(2.5*b),zero_s_ratio:zero.s/(5*b)});
 }
 for(let j=0;j<=24;j++){const mu=10**(-8+j*.25),rr=row(bisect(s=>curve(s,0)-mu,0,.99),0);critical.push({...rr,requested_mu:mu,amplitude_ratio:rr.x/(5*mu)**.25,stability_ratio:(1-rr.lambda1)/(4*mu)})}
 for(const b of [-.05,0,.03,.1])for(let j=0;j<=200;j++)curves.push(row(j*.65/200,b));
 const all=[...folds.flatMap(f=>[f.fold,f.zero,f.lower,f.upper]),...critical,...curves];
 const summary={folds:folds.length,critical:critical.length,curve_points:curves.length,max_residual:Math.max(...all.map(z=>z.residual)),max_fold_multiplier_error:Math.max(...folds.map(f=>Math.abs(f.fold.lambda1-1))),coexistence_cases:folds.filter(f=>f.lower.lambda1>1&&f.upper.lambda1<1&&Math.abs(f.upper.lambda2)<1&&Math.abs(1+f.fold.mu/2)<1).length,critical_stable:critical.filter(f=>f.lambda1<1&&Math.abs(f.lambda2)<1).length,smallest_fold:folds[0],smallest_critical:critical[0]};
 if(summary.max_residual>1e-12||summary.coexistence_cases!==8||summary.critical_stable!==25||summary.max_fold_multiplier_error>1e-12)throw Error(JSON.stringify(summary));
 return {summary,folds,critical,curves};
}
function plot(d){
 const colors=["#0072B2","#009E73","#D55E00","#CC79A7"];
 const X=m=>88+(m+.025)/.125*400,Y=x=>365-x/.81*290;
 const U=m=>590+(Math.log10(m)+8)/6*345,V=x=>365-(Math.log10(x)+2)/1.65*290;
 let s='<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="440" viewBox="0 0 1000 440"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" font-size="13" fill="#222"><text x="88" y="26" font-size="18" font-weight="bold">A. Equilibria and fold</text><text x="590" y="26" font-size="18" font-weight="bold">B. Degenerate critical scaling</text><defs><clipPath id="a"><rect x="88" y="75" width="400" height="290"/></clipPath></defs>';
 for(const x of [0,.2,.4,.6,.8])s+=`<path d="M88 ${Y(x)}H488" stroke="#ddd"/><text x="77" y="${Y(x)+4}" text-anchor="end">${x.toFixed(1)}</text>`;
 for(const m of [-.025,0,.025,.05,.075,.1])s+=`<path d="M${X(m)} 75V365" stroke="#ddd"/><text x="${X(m)}" y="385" text-anchor="middle">${m.toFixed(3)}</text>`;
 s+='<g clip-path="url(#a)">';
 for(const [i,b] of [-.05,0,.03,.1].entries()){const data=d.curves.filter(r=>r.b===b);for(const stable of [true,false]){let rows=data.filter(r=>stable?r.slope>=0:r.slope<0);if(rows.length)s+=`<path d="M${rows.map(r=>`${X(r.mu).toFixed(3)},${Y(r.x).toFixed(3)}`).join(" L")}" fill="none" stroke="${colors[i]}" stroke-width="2.4" ${stable?'':'stroke-dasharray="6 4"'}/>`;} }
 s+='</g><path d="M88 75V365H488" fill="none" stroke="#222"/>';
 for(const [i,b] of [-.05,0,.03,.1].entries())s+=`<path d="M${88+i*101} 53h20" stroke="${colors[i]}" stroke-width="3"/><text x="${112+i*101}" y="57">b=${b}</text>`;
 for(const m of [1e-8,1e-6,1e-4,.01])s+=`<path d="M${U(m)} 75V365" stroke="#ddd"/><text x="${U(m)}" y="385" text-anchor="middle">${m.toExponential(0)}</text>`;
 for(const x of [.01,.03,.1,.3])s+=`<path d="M590 ${V(x)}H935" stroke="#ddd"/><text x="580" y="${V(x)+4}" text-anchor="end">${x}</text>`;
 s+=`<path d="M${d.critical.map(r=>`${U(r.requested_mu).toFixed(3)},${V((5*r.requested_mu)**.25).toFixed(3)}`).join(" L")}" stroke="#D55E00" stroke-width="2" stroke-dasharray="5 3" fill="none"/>`;
 s+=d.critical.map(r=>`<circle cx="${U(r.requested_mu).toFixed(3)}" cy="${V(r.x).toFixed(3)}" r="3" fill="#0072B2"/>`).join("");
 s+='<path d="M590 75V365H935" stroke="#222" fill="none"/><text x="285" y="408" text-anchor="middle">Parameter μ</text><text x="762" y="408" text-anchor="middle">Parameter μ (log scale)</text><text transform="translate(22 225) rotate(-90)" text-anchor="middle">Positive equilibrium amplitude x</text><text transform="translate(536 225) rotate(-90)" text-anchor="middle">Amplitude x (log scale)</text><text x="600" y="53" fill="#0072B2">● numerical equilibrium</text><text x="790" y="53" fill="#D55E00">-- (5μ)^(1/4)</text><text x="88" y="429" font-size="11">Synthetic bounded map. Solid: stable; dashed: unstable. Origin omitted.</text></g></svg>';
 return s
}
const d=calculate(),svg=plot(d);if(JSON.stringify(d)!==JSON.stringify(calculate())||svg!==plot(calculate()))throw Error('repeat mismatch');fs.writeFileSync('sweep.json',JSON.stringify(d,null,2)+'\n');fs.writeFileSync('quintic.svg',svg);console.log(JSON.stringify(d.summary,null,2));
