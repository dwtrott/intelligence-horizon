function sweep(){
 const gamma=.6,b=.3,M=1+b*b/(gamma*gamma),rows=[];
 for(let i=0;i<=100;i++){
  const S=(i-50)/500,A=S-b*b/gamma;
  // numerically stable leading eigenvalue via determinant / other eigenvalue
  const low=(A-gamma-Math.hypot(A+gamma,2*b))/2;
  const exact=(-gamma*S)/low;
  const corrected=S/M;
  const bound=b*b*exact*exact/(gamma*gamma*(gamma-Math.abs(exact)));
  if(Math.abs(exact-corrected)>bound+1e-14 || Math.sign(exact)!==Math.sign(S)) throw Error("bound or inertia");
  rows.push({S,A,exact,static:S,corrected,bound});
 }
 const max=k=>Math.max(...rows.map(r=>Math.abs(r[k]-r.exact)));
 const results={gamma,b,M,points:rows.length,max_static_error:max("static"),max_corrected_error:max("corrected"),max_bound_violation:Math.max(...rows.map(r=>Math.abs(r.corrected-r.exact)-r.bound)),exact_slope:(rows[51].exact-rows[49].exact)/.004,corrected_slope:1/M,rows};
 const x=r=>60+(r.S+.1)*3000,y=v=>250-v*1900;
 const p=k=>rows.map((r,i)=>`${i?"L":"M"}${x(r).toFixed(2)},${y(r[k]).toFixed(2)}`).join(" ");
 const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="740" height="530" viewBox="0 0 740 530"><rect width="740" height="530" fill="white"/><g font-family="sans-serif" font-size="14" fill="#202b37"><text x="60" y="25" font-size="20">Slow-mode memory correction (synthetic)</text><path d="M60 60 V440 H660 M60 250 H660 M360 60 V440" stroke="#a0a8ae" fill="none"/><text x="350" y="480" text-anchor="middle">Static Schur complement S</text><text x="17" y="250" transform="rotate(-90 17 250)" text-anchor="middle">Leading eigenvalue</text>${[-.1,-.05,0,.05,.1].map(v=>`<text x="${x({S:v})}" y="460" text-anchor="middle">${v}</text><text x="50" y="${y(v)+5}" text-anchor="end">${v}</text>`).join("")}${[{k:"static",c:"#b26a00",t:"Static S",dash:"6 4"},{k:"exact",c:"#1b4965",t:"Full",dash:"none"},{k:"corrected",c:"#c23b60",t:"Mass corrected",dash:"3 3"}].map((r,i)=>`<path d="${p(r.k)}" stroke="${r.c}" stroke-width="3" stroke-dasharray="${r.dash}" fill="none"/><line x1="${75+200*i}" x2="${105+200*i}" y1="505" y2="505" stroke="${r.c}" stroke-width="3" stroke-dasharray="${r.dash}"/><text x="${113+200*i}" y="510">${r.t}</text>`).join("")}</g></svg>`;
 return {results,svg};
}
const fs=require("node:fs"); const a=sweep(); fs.writeFileSync("sweep.json",JSON.stringify(a.results,null,2)+"\n"); fs.writeFileSync("sweep.svg",a.svg+"\n");
