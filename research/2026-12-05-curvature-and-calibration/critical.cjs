function critical(){
 const a=.8,gamma=.8,r=.8,rows=[];
 for(let i=0;i<=80;i++){let c=-.5+i*.01875,gain=a+gamma*c,x=0;if(gain>1+1e-12){let lo=1e-10,hi=1;for(let j=0;j<100;j++){let m=(lo+hi)/2;if(Math.tanh(gain*m)>m)lo=m;else hi=m}x=(lo+hi)/2}let e=gain*(1-x*x);rows.push({c,gain,x,zeroRadius:Math.max(Math.abs(gain),r),branchRadius:Math.max(Math.abs(e),r),residual:Math.abs(Math.tanh(gain*x)-x),crossAtZero:0,crossAtBranch:gamma*x*(1-x*x)})}
 if(Math.max(...rows.map(r=>r.residual))>1e-12)throw Error("residual");
 return {a,gamma,r,criticalC:(1-a)/gamma,rows};
}
function criticalPlot(d){let b='<rect width="880" height="570" fill="white"/><text x="35" y="36" font-size="23" font-weight="bold">Interaction-gated criticality with zero cross-Jacobian at the origin branch</text>';
const X=c=>70+(c+.5)/1.5*760,Y=x=>305-x*220,Z=r=>515-(r-.4)/1.3*130;
for(const q of [-1,-.5,0,.5,1]){if(q<0)continue;b+=`<line x1="70" x2="830" y1="${Y(q)}" y2="${Y(q)}" stroke="#ddd"/><text x="58" y="${Y(q)+4}" text-anchor="end" font-size="13">${q}</text>`}for(const q of [.5,1,1.5])b+=`<line x1="70" x2="830" y1="${Z(q)}" y2="${Z(q)}" stroke="${q===1?"#D55E00":"#ddd"}" stroke-dasharray="${q===1?"5 4":"none"}"/><text x="58" y="${Z(q)+4}" text-anchor="end" font-size="13">${q}</text>`;
b+=`<text x="73" y="70" font-size="15">Positive equilibrium amplitude (negative branch omitted)</text><path d="M${d.rows.map(v=>`${X(v.c)},${Y(v.x)}`).join(" L")}" fill="none" stroke="#0072B2" stroke-width="3"/><text x="73" y="365" font-size="15">Spectral radius: zero branch (orange), positive branch / stable zero (blue)</text>`;
for(const [k,col] of [["zeroRadius","#D55E00"],["branchRadius","#0072B2"]])b+=`<path d="M${d.rows.map(v=>`${X(v.c)},${Z(v[k])}`).join(" L")}" fill="none" stroke="${col}" stroke-width="2.6"/>`;
b+=`<line x1="${X(d.criticalC)}" x2="${X(d.criticalC)}" y1="80" y2="515" stroke="#555" stroke-dasharray="4 4"/><text x="${X(d.criticalC)+8}" y="95" font-size="14">c = 0.25</text>`;
for(const c of [-.5,0,.25,.5,1])b+=`<text x="${X(c)}" y="535" font-size="13" text-anchor="middle">${c}</text>`;b+='<text x="450" y="558" font-size="15" text-anchor="middle">Externally maintained capability level c</text>';
return `<svg xmlns="http://www.w3.org/2000/svg" width="880" height="570" viewBox="0 0 880 570" font-family="Arial,sans-serif">${b}</svg>\n`;}
module.exports={critical,criticalPlot};
if(require.main===module){const fs=require('fs');const d=critical();fs.writeFileSync('critical.json',JSON.stringify(d,null,2)+'\n');fs.writeFileSync('critical.svg',criticalPlot(d));}
