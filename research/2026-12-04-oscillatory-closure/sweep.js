// node sweep.js > sweep.json; node sweep.js svg > sweep.svg
function sweep(){
 const rows=[];let residual=0;
 for(let i=0;i<=150;i++){
  const b=4.5+i/100,p=x=>x*x*x+3*x*x+(7-b)*x+5;
  let l=-5,h=-2;if(!(p(l)<0&&p(h)>0))throw Error("bracket");
  for(let j=0;j<70;j++){const m=(l+h)/2;if(p(m)>0)h=m;else l=m;}
  const r=(l+h)/2,a=(-3-r)/2,w=Math.sqrt(-5/r-a*a);
  const re=a*a*a-3*a*w*w+3*(a*a-w*w)+(7-b)*a+5,im=3*a*a*w-w*w*w+6*a*w+(7-b)*w;
  residual=Math.max(residual,Math.abs(p(r)),Math.hypot(re,im));
  if(!(w>0&&Math.sign(a)===Math.sign(b-16/3)))throw Error("classification");
  rows.push({b,real_root:r,pair_real:a,pair_imag:w,static_schur:-1,mass:1-b/5});
 }
 if(residual>1e-11)throw Error("residual");
 return {rows,summary:{n:rows.length,critical_b:16/3,critical_omega:Math.sqrt(5/3),crossing_slope:9/64,false_stable_static:rows.filter(r=>r.pair_real>0).length,max_polynomial_residual:residual}};
}
function plot(rows){
 const x=b=>65+(b-4.5)/1.5*575,y=v=>265-(v+.15)/.3*210;
 return `<svg xmlns="http://www.w3.org/2000/svg" width="700" height="340" viewBox="0 0 700 340"><rect width="700" height="340" fill="white"/><g font-family="sans-serif" font-size="12" fill="#253340"><text x="350" y="25" text-anchor="middle" font-size="19">Oscillatory spectral transition missed by static closure</text><rect x="${x(16/3)}" y="55" width="${640-x(16/3)}" height="210" fill="#f6e4dc"/>${[-.15,-.1,-.05,0,.05,.1,.15].map(v=>`<line x1="65" x2="640" y1="${y(v)}" y2="${y(v)}" stroke="${v===0?'#475569':'#ddd'}"/><text x="57" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`).join('')}${[4.5,5,5.5,6].map(v=>`<text x="${x(v)}" y="285" text-anchor="middle">${v}</text>`).join('')}<polyline points="${rows.map(r=>x(r.b).toFixed(2)+','+y(r.pair_real).toFixed(2)).join(' ')}" fill="none" stroke="#246c92" stroke-width="3"/><line x1="${x(16/3)}" x2="${x(16/3)}" y1="55" y2="265" stroke="#ad572a" stroke-dasharray="5 4"/><circle cx="${x(16/3)}" cy="${y(0)}" r="5" fill="#ad572a"/><text x="${x(16/3)+8}" y="90">b = 16/3</text><text x="352" y="307" text-anchor="middle">Nonreciprocal feedback b</text><text transform="translate(18 160) rotate(-90)" text-anchor="middle">Real part of complex pair</text><text x="350" y="328" text-anchor="middle">Static Schur = -1 for every b (outside axis); shaded = actual instability.</text></g></svg>\n`;
}
const a=sweep();if(JSON.stringify(a)!==JSON.stringify(sweep()))throw Error("repeat mismatch");if(process.argv[2]==="svg")process.stdout.write(plot(a.rows));else console.log(JSON.stringify(a,null,2));
