function sweep(){
 const gamma=.6,b=.3,d=.1875,p=.25, rows=[];
 let maxRecon=0,maxEq=0,maxSlowViolation=0,checks=0;
 for(let i=0;i<=120;i++){
  const mu=-.4+i*.005, S=mu+b*b/gamma;
  const disc=Math.hypot(mu+gamma,2*b), l1=(mu-gamma+disc)/2,l2=(mu-gamma-disc)/2;
  // orthogonal mean/difference basis
  const k11=(mu-gamma+2*b)/2,k22=(mu-gamma-2*b)/2,k12=(mu+gamma)/2;
  const w11=(k11+1)/d,w22=(k22+1)/d,w12=k12/d;
  const a1=Math.log(p/(1-p))-p*(w11+w12),a2=Math.log(p/(1-p))-p*(w22+w12);
  const s=x=>1/(1+Math.exp(-x));
  maxEq=Math.max(maxEq,Math.abs(s(a1+p*(w11+w12))-p),Math.abs(s(a2+p*(w22+w12))-p));
  const j11=d*w11-1,j22=d*w22-1,j12=d*w12;
  maxRecon=Math.max(maxRecon,Math.abs((j11+j22+2*j12)/2-mu),Math.abs((j11+j22-2*j12)/2+gamma),Math.abs((j11-j22)/2-b));
  if(Math.abs(S)>1e-12 && Math.sign(S)!==Math.sign(l1))throw Error("inertia");
  if(l2>=0)throw Error("transverse eigenvalue");
  if(Math.abs(l1)<gamma){const bound=b*b*Math.abs(l1)/(gamma*(gamma-Math.abs(l1)));maxSlowViolation=Math.max(maxSlowViolation,Math.abs(l1-S)-bound);checks++;}
  rows.push({mu,naive:mu,corrected:S,full:l1,stable:l2});
 }
 if(maxEq>1e-12||maxRecon>1e-12||maxSlowViolation>1e-12)throw Error("verification");
 return {gamma,b,equilibrium:[p,p],true_crossing:-b*b/gamma,naive_crossing:0,maxEq,maxRecon,maxSlowViolation,checks,rows};
}
function render(r){
 const w=720,h=440,x=v=>75+(v+.4)/.6*600,y=v=>365-(v+.45)/.85*305;
 const lines=['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="440" viewBox="0 0 720 440">','<rect width="720" height="440" fill="white"/>','<g font-family="sans-serif" fill="#17263a">','<text x="24" y="28" font-size="19">Eliminated stable modes shift the critical point</text>','<text x="24" y="48" font-size="12">Analytical sigmoid example; not LLM data</text>'];
 for(const v of [-.4,-.3,-.2,-.1,0,.1,.2])lines.push(`<line x1="${x(v)}" x2="${x(v)}" y1="60" y2="365" stroke="#e5e7eb"/><text x="${x(v)}" y="385" font-size="12" text-anchor="middle">${v.toFixed(1)}</text>`);
 for(const v of [-.4,-.2,0,.2,.4])lines.push(`<line x1="75" x2="675" y1="${y(v)}" y2="${y(v)}" stroke="${v===0?'#555':'#e5e7eb'}"/><text x="65" y="${y(v)+4}" text-anchor="end" font-size="12">${v.toFixed(1)}</text>`);
 lines.push(`<rect x="${x(r.true_crossing)}" y="60" width="${x(0)-x(r.true_crossing)}" height="305" fill="#eacb9a" opacity=".25"/>`);
 for(const [key,col] of [["naive","#8b97a5"],["corrected","#ba6b25"],["full","#216c96"]])lines.push(`<polyline points="${r.rows.map(o=>`${x(o.mu).toFixed(3)},${y(o[key]).toFixed(3)}`).join(" ")}" stroke="${col}" stroke-width="2.7" fill="none"/>`);
 lines.push(`<circle cx="${x(r.true_crossing)}" cy="${y(0)}" r="5" fill="#216c96"/><text x="${x(r.true_crossing)-7}" y="${y(0)-9}" font-size="12" text-anchor="end">True crossing −0.15</text>`,`<text x="375" y="405" text-anchor="middle" font-size="13">Retained block μ</text>`,`<text transform="translate(17 212) rotate(-90)" text-anchor="middle" font-size="12">Stability margin / eigenvalue</text>`);
 let k=0;for(const [label,col] of [["Naive projection","#8b97a5"],["Schur correction","#ba6b25"],["Full leading eigenvalue","#216c96"]]){const xx=85+k*200;lines.push(`<line x1="${xx}" x2="${xx+24}" y1="427" y2="427" stroke="${col}" stroke-width="3"/><text x="${xx+30}" y="431" font-size="11">${label}</text>`);k++;}
 lines.push("</g></svg>");return lines.join("\n")+"\n";
}
const fs=require('node:fs'); const r=sweep(); const s=render(r); if(JSON.stringify(sweep())!==JSON.stringify(r)||render(sweep())!==s)throw Error('repeat'); fs.writeFileSync('sweep.json',JSON.stringify(r,null,2)+'\n'); fs.writeFileSync('sweep.svg',s); console.log(JSON.stringify({maxEq:r.maxEq,maxRecon:r.maxRecon,maxSlowViolation:r.maxSlowViolation,checks:r.checks}));
