function plot(r){
 const colors=["#0072B2","#009E73","#D55E00"],etas=[1e-5,1e-4,1e-3],ns=[8,16,32];
 let s='<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="365" viewBox="0 0 1050 365"><rect width="1050" height="365" fill="white"/><g font-family="Arial,sans-serif" fill="#222"><text x="20" y="24" font-size="16" font-weight="bold">MIMO pulse identification: measured uncertainty and finite-memory tradeoffs</text>';
 const esc=t=>String(t).replace(/&/g,"&amp;").replace(/</g,"&lt;");
 const panels=[{title:"Certified count coverage (%)",min:0,max:35,ticks:[0,10,20,30],f:v=>100*v.cert/v.known},{title:"Incorrect unstable counts",min:0,max:35,ticks:[0,10,20,30],f:v=>v.wrong},{title:"Held-out full FIR MSE (log10)",min:-8,max:-4,ticks:[-8,-7,-6,-5,-4],f:v=>Math.log10(v.mse[3])}];
 for(let p=0;p<3;p++){let x=55+p*350,y=64,w=270,h=230,P=panels[p],Y=v=>y+h-(v-P.min)/(P.max-P.min)*h,X=i=>x+25+i*110;
 s+=`<text x="${x}" y="45" font-size="13" font-weight="bold">${esc(P.title)}</text>`;
 for(let v of P.ticks)s+=`<path d="M${x} ${Y(v)}h${w}" stroke="#ddd"/><text x="${x-7}" y="${Y(v)+4}" text-anchor="end" font-size="11">${v}</text>`;
 for(let i=0;i<3;i++)s+=`<text x="${X(i)}" y="312" text-anchor="middle" font-size="11">${ns[i]}</text>`;
 for(let i=0;i<3;i++){let vals=r.agg.filter(v=>v.eta===etas[i]);s+=`<polyline points="${vals.map((v,j)=>`${X(j)},${Y(P.f(v))}`).join(" ")}" fill="none" stroke="${colors[i]}" stroke-width="2.4"/>`;for(let j=0;j<3;j++)s+=`<circle cx="${X(j)}" cy="${Y(P.f(vals[j]))}" r="4" fill="${colors[i]}"/>`}
 s+=`<text x="${x+w/2}" y="330" font-size="11" text-anchor="middle">Measured impulse coefficients</text>`;}
 for(let i=0;i<3;i++)s+=`<line x1="${335+i*135}" x2="${355+i*135}" y1="350" y2="350" stroke="${colors[i]}" stroke-width="3"/><text x="${360+i*135}" y="354" font-size="11">noise ${etas[i]}</text>`;
 return s+'</g></svg>\n';
}
const fs=require('node:fs');const path=require('node:path');fs.writeFileSync(path.join(__dirname,'summary.svg'),plot(JSON.parse(fs.readFileSync(path.join(__dirname,'results.json'),'utf8'))));
