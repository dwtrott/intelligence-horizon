// Frozen finite-amplitude experiment. Run: node run.cjs
function experiment(){
const params=[[-.4,-.3,0],[-.4,-.3,1.2],[-.4,.02,-1.2],[.02,-.3,.4]], ts=[.05,.2,.4], ds=[.005,.02,.08,.2], ns=[0,1e-6,1e-4], C=1.2;
let seed=47381;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
function flow(x,y,t,a,b,c){
 const v=x/Math.sqrt(1-x*x), I=(Math.asinh(v*Math.exp(a*t))-Math.asinh(v))/a;
 const k=b*t+c*I;return y*Math.exp(k)/Math.sqrt(1+y*y*Math.expm1(2*k));
}
function bounds(a,b,t,d,eta){
 const phi=Math.expm1(a*t)/a, K=Math.exp(b*t)*phi;
 const X=Math.abs(Math.expm1(2*a*t)), mX=Math.min(1,1+d*d*Math.expm1(2*a*t));
 const ex=d*d*X/(2*mX**1.5), w=C*d*phi/Math.sqrt(mX);
 const lo=b*t-w, hi=b*t+w, Y=Math.max(Math.abs(Math.expm1(2*lo)),Math.abs(Math.expm1(2*hi)));
 const mY=Math.min(1,1+d*d*Math.expm1(2*lo));
 const ey=d*d/mY**1.5+1.5*d*d*Y/mY**2.5;
 const bias=C*(ex+(1+ex)*(Math.cosh(w)-1+Math.exp(w)*ey));
 return {K,bias,noise:eta/(d*d*K),bound:bias+eta/(d*d*K)};
}
const rows=[], cells=[];
for(let p=0;p<params.length;p++){const [a,b,c]=params[p];
 for(const t of ts)for(const d of ds)for(const eta of ns){
 const {K,bias,noise,bound}=bounds(a,b,t,d,eta);
 let ma=0,mn=0,cert=0,bad=0,viol=0,max=0;
 for(let i=0;i<32;i++){
 let q=0; for(const sx of [-1,1])for(const sy of [-1,1])q+=sx*sy*(flow(sx*d,sy*d,t,a,b,c)+eta*(2*rand()-1));
 q/=4*d*d;
 const jet=q/K, naive=q/t, err=Math.abs(jet-c), sign=jet>bound?1:jet< -bound?-1:0;
 ma+=err;mn+=Math.abs(naive-c);max=Math.max(max,err);
 cert+=+(sign!==0);bad+=+(sign!==0&&sign!==Math.sign(c));viol+=+(err>bound+1e-10);
 rows.push({p,t,d,eta,i,q,jet,naive,err,bias,noise,bound,sign});
 }
 cells.push({p,t,d,eta,K,bias,noise,bound,mae:ma/32,naiveMAE:mn/32,cert,bad,viol,max});
 }}
const grouped=[];
for(const t of ts)for(const d of ds)for(const eta of ns){
 const cs=cells.filter(x=>x.t===t&&x.d===d&&x.eta===eta);
 grouped.push({t,d,eta,mae:cs.reduce((s,x)=>s+x.mae,0)/4,naiveMAE:cs.reduce((s,x)=>s+x.naiveMAE,0)/4,cert:cs.reduce((s,x)=>s+x.cert,0),total:128});
}
const totals={draws:rows.length,cells:cells.length,violations:cells.reduce((s,x)=>s+x.viol,0),incorrect:cells.reduce((s,x)=>s+x.bad,0),cert:cells.reduce((s,x)=>s+x.cert,0)};
return {params,ts,ds,ns,totals,cells,grouped,rows};
}
function plot(o){
 const W=860,H=440, xs=[100,280,460,640],colors=['#287a9f','#b45d35'];
 let s='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#253348"><text x="40" y="33" font-size="21" font-weight="bold">Finite-amplitude interaction recovery</text><text x="40" y="57" font-size="13">Constructed bounded ODEs · delay 0.4 · 128 draws per radius · log MAE</text>';
 const yp=v=>310-(Math.log10(Math.max(v,1e-4))+4)*44;
 for(let k=-4;k<=1;k++)s+='<line x1="80" x2="755" y1="'+yp(10**k)+'" y2="'+yp(10**k)+'" stroke="#dce3e8"/><text x="70" y="'+(yp(10**k)+4)+'" text-anchor="end" font-size="11">10^'+k+'</text>';
 for(let j=0;j<2;j++){
 const eta=o.ns[j+1],c=colors[j], g=o.grouped.filter(x=>x.t===.4&&x.eta===eta);
 for(const key of ['mae','naiveMAE']){
 const d=g.map((v,i)=>(i?'L':'M')+xs[i]+' '+yp(v[key])).join(' ');
 s+='<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="2.5" '+(key==='naiveMAE'?'stroke-dasharray="6 4"':'')+'/>';
 for(let i=0;i<g.length;i++)s+='<circle cx="'+xs[i]+'" cy="'+yp(g[i][key])+'" r="4" fill="'+c+'"/>';
 }}
 for(let i=0;i<4;i++)s+='<text x="'+xs[i]+'" y="334" text-anchor="middle" font-size="13">'+o.ds[i]+'</text>';
 s+='<text x="410" y="358" text-anchor="middle" font-size="13">Pulse radius</text><text x="80" y="387" font-size="13" fill="'+colors[0]+'">Blue: noise 1e-6</text><text x="280" y="387" font-size="13" fill="'+colors[1]+'">Orange: noise 1e-4</text><text x="80" y="410" font-size="13">Solid: transported jet; dashed: divide by delay. Noisy synthetic data, not LLM measurements.</text></g></svg>';
 return s;
}
if(typeof module!=='undefined')module.exports={experiment,plot};
if(typeof require!=='undefined' && require.main===module){const fs=require('fs'),o=experiment();fs.writeFileSync('results.json',JSON.stringify(o)+'\n');fs.writeFileSync('summary.svg',plot(o)+'\n');}
