function plotMAE(out){
const ds=[.01,.03,.06,.12],etas=[1e-7,1e-5,1e-4],methods=[['maeC','#177e89','Two-delay corrected'],['mae1','#d95f02','One-step naive'],['mae8','#555555','Eight-step naive']];
const y=v=>340-(Math.log10(v)+4)*40;
let s='<svg xmlns="http://www.w3.org/2000/svg" width="900" height="450" viewBox="0 0 900 450"><rect width="900" height="450" fill="white"/><g font-family="sans-serif" fill="#17212b"><text x="40" y="30" font-size="20">Mean absolute error of effective cubic coefficient</text>';
for(let j=0;j<3;j++){let x=55+j*290;s+='<text x="'+x+'" y="68" font-size="15">Noise '+etas[j]+'</text>';
for(let k=-4;k<=2;k++){let yy=y(10**k);s+='<path d="M'+x+' '+yy+'h230" stroke="#dddddd"/><text x="'+(x-5)+'" y="'+(yy+4)+'" font-size="10" text-anchor="end">1e'+k+'</text>';}
for(const [key,col] of methods){let pts=ds.map((d,i)=>[x+10+70*i,y(out.summary[etas[j]+'|'+d][key])]);s+='<polyline points="'+pts.map(p=>p.join(',')).join(' ')+'" fill="none" stroke="'+col+'" stroke-width="2"/>';for(const p of pts)s+='<circle cx="'+p[0]+'" cy="'+p[1]+'" r="3" fill="'+col+'"/>';}
for(let i=0;i<4;i++)s+='<text x="'+(x+10+70*i)+'" y="360" font-size="11" text-anchor="middle">'+ds[i]+'</text>';s+='<text x="'+(x+115)+'" y="385" text-anchor="middle" font-size="12">Pulse amplitude</text>';}
for(let i=0;i<3;i++){const [,c,l]=methods[i];let x=45+i*230;s+='<path d="M'+x+' 415h20" stroke="'+c+'" stroke-width="3"/><text x="'+(x+27)+'" y="419" font-size="13">'+l+'</text>';}return s+'</g></svg>';
}
if(typeof module!=='undefined')module.exports={plotMAE};
if(typeof require!=='undefined'&&require.main===module){const fs=require('fs');fs.writeFileSync('mae.svg',plotMAE(JSON.parse(fs.readFileSync('results.json','utf8'))));}
