function forecastPlot(r){
 const models=["persistence","historical","null","additive","interaction"],labels=["Persistence","Historical mean","Common-driver null","Additive precursor","Nonlinear interaction"],colors=["#666666","#999999","#0072B2","#009E73","#D55E00"];
 let svg='<svg xmlns="http://www.w3.org/2000/svg" width="850" height="440" viewBox="0 0 850 440"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#222"><text x="425" y="27" text-anchor="middle" font-size="19">Held-out treatment and chronological transfer</text><text x="425" y="49" text-anchor="middle" font-size="12">Fractional log loss above persistence (lower is better)</text>';
 for(const [i,t] of ["math","nli"].entries()){
  const x0=178+i*415,y0=112,w=202,max=i===0?.065:.27,s=r.summaries[t];
  svg+=`<text x="${x0+w/2}" y="80" text-anchor="middle" font-size="15">${t.toUpperCase()} (24 forecasts)</text>`;
  for(let j=0;j<=4;j++){let x=x0+w*j/4;svg+=`<line x1="${x}" x2="${x}" y1="95" y2="332" stroke="#ddd"/><text x="${x}" y="349" text-anchor="middle" font-size="10">${(max*j/4).toFixed(3)}</text>`}
  for(let j=0;j<models.length;j++){let v=s.accuracy[models[j]].logloss-s.accuracy.persistence.logloss,y=y0+j*46;svg+=`<text x="${x0-7}" y="${y+12}" text-anchor="end" font-size="11">${labels[j]}</text><rect x="${x0}" y="${y}" width="${Math.max(0,w*v/max)}" height="18" fill="${colors[j]}"/><text x="${x0+Math.max(0,w*v/max)+4}" y="${y+12}" font-size="10">${v.toFixed(3)}</text>`}
 }
 svg+='<text x="425" y="391" text-anchor="middle" font-size="12">Six curriculum treatments, four test origins per target per treatment.</text><text x="425" y="410" text-anchor="middle" font-size="12">Not independent seed replication; no causal inference.</text></g></svg>';return svg;
}
import {readFileSync,writeFileSync} from 'node:fs';
const r=JSON.parse(readFileSync(new URL('results.json',import.meta.url),'utf8'));
writeFileSync(new URL('forecast.svg',import.meta.url),forecastPlot(r));
