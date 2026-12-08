function run(){
let seed=762013;const rng=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
const rows=[],summary={},A=.2,B=.2;
for(const [a,b] of [[.08,-.18],[-.08,.18],[.12,0],[-.12,0],[.12,-.12],[0,0]])for(const rho of [.5,.9])for(const d of [.01,.03,.06,.12]){
 let x=d,y=0,X=d,Y=0,U=0,V=0,W=0,h=0,q=0;const tdata={};
 for(let t=1;t<=8;t++){
  W+=A*U*(X*X+X*d+d*d)+B*(U*Y+d*V)+A*X**5+B*X**3*Y;
  const inc=X*(A*X*X+B*Y);
  [X,Y,U,V]=[Math.min(1,X+inc),rho*Y+(1-rho)*X*X,U+inc,rho*V+(1-rho)*U*(X+d)];
  [x,y]=[x+x*(1-x*x)*(a*x*x+b*y),rho*y+(1-rho)*x*x];
  q+=a+b*h;h=rho*h+1-rho;
  if(t===1||t===8)tdata[t]={x,W,q,actualRemainder:Math.abs(x-d-q*d**3)};
 }
 const H=8-(1-rho**8)/(1-rho);
 for(const eta of [1e-7,1e-5,1e-4])for(let rep=0;rep<32;rep++){
  const measure=t=>(tdata[t].x+eta*(2*rng()-1)-(-tdata[t].x+eta*(2*rng()-1)))/2;
  const q1=(measure(1)-d)/d**3,q8=(measure(8)-d)/d**3;
  const eb1=(tdata[1].W+eta)/d**3,eb8=(tdata[8].W+eta)/d**3;
  const bh=(q8-8*q1)/H,ch=q1+bh,bc=(1+0)*eb8/H+Math.abs(1-8/H)*eb1,bb=(eb8+8*eb1)/H;
  const sign=(v,e)=>Math.abs(v)>e?Math.sign(v):0,cs=sign(ch,bc),bs=sign(bh,bb),c=a+b;
  const violation=Math.abs(ch-c)>bc+1e-9||Math.abs(bh-b)>bb+1e-9||Math.abs(q1-a)>eb1+1e-9||Math.abs(q8-tdata[8].q)>eb8+1e-9||[1,8].some(t=>tdata[t].actualRemainder>tdata[t].W+1e-9);
  const row={a,b,rho,d,eta,rep,q1,q8,bh,ch,bc,bb,cs,bs,violation};rows.push(row);
  const key=eta+'|'+d,s=summary[key]??={n:0,cNonzero:0,bNonzero:0,certC:0,certB:0,wrong:0,violations:0,maeC:0,maeB:0,mae1:0,mae8:0,naive1Wrong:0,naive8Wrong:0};
  s.n++;s.cNonzero+=+(c!==0);s.bNonzero+=+(b!==0);s.certC+=+(cs!==0);s.certB+=+(bs!==0);s.wrong+=+(cs!==0&&cs!==Math.sign(c))+ +(bs!==0&&bs!==Math.sign(b));s.violations+=+violation;s.maeC+=Math.abs(ch-c);s.maeB+=Math.abs(bh-b);s.mae1+=Math.abs(q1-c);s.mae8+=Math.abs(q8/8-c);s.naive1Wrong+=+(c!==0&&Math.sign(q1)!==Math.sign(c));s.naive8Wrong+=+(c!==0&&Math.sign(q8)!==Math.sign(c));
 }
}
for(const s of Object.values(summary))for(const k of ['maeC','maeB','mae1','mae8'])s[k]/=s.n;
return {rows,summary};
}
function plot(out){
const ds=[.01,.03,.06,.12],etas=[1e-7,1e-5,1e-4],colors=['#177e89','#d95f02','#555555'];
let s='<svg xmlns="http://www.w3.org/2000/svg" width="900" height="450" viewBox="0 0 900 450"><rect width="900" height="450" fill="white"/><g font-family="sans-serif" fill="#17212b"><text x="40" y="30" font-size="20">Delayed cubic sign identification: constructed bounded maps</text>';
for(let j=0;j<3;j++){let x=45+j*290;s+='<text x="'+x+'" y="65" font-size="15">Noise '+etas[j]+'</text><text x="'+x+'" y="89" font-size="12">Effective cubic sign coverage (%)</text>';
for(let k=0;k<=4;k++){let y=340-k*55;s+='<path d="M'+x+' '+y+'h240" stroke="#dddddd"/><text x="'+(x-4)+'" y="'+(y+4)+'" font-size="10" text-anchor="end">'+25*k+'</text>';}
for(let i=0;i<4;i++){const v=out.summary[etas[j]+'|'+ds[i]],p=100*v.certC/v.cNonzero,q=100*v.certB/v.bNonzero,xx=x+15+i*59;s+='<rect x="'+xx+'" y="'+(340-2.2*p)+'" width="20" height="'+2.2*p+'" fill="'+colors[0]+'"/><rect x="'+(xx+22)+'" y="'+(340-2.2*q)+'" width="20" height="'+2.2*q+'" fill="'+colors[1]+'"/><text x="'+(xx+20)+'" y="360" font-size="11" text-anchor="middle">'+ds[i]+'</text>';}
s+='<text x="'+(x+120)+'" y="385" text-anchor="middle" font-size="12">Pulse amplitude</text>';}
return s+'<rect x="45" y="410" width="14" height="14" fill="'+colors[0]+'"/><text x="65" y="422" font-size="13">Effective cubic a+b</text><rect x="250" y="410" width="14" height="14" fill="'+colors[1]+'"/><text x="270" y="422" font-size="13">Hidden coupling b</text></g></svg>';
}
if(typeof module!=='undefined')module.exports={run,plot};
if(typeof require!=='undefined'&&require.main===module){const fs=require('fs'),out=run();fs.writeFileSync('results.json',JSON.stringify(out));fs.writeFileSync('summary.svg',plot(out));}
