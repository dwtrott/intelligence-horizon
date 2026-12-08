function plot(o){
const W=860,H=490,colors=["#176b91","#c05b36"],labels=["Clustered positive","Diffuse positive","Alternating signed","Slow signed"];
let a=[`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#172b3b"><text x="35" y="32" font-size="20" font-weight="bold">Memory consolidation: guaranteed versus actual worst-case error</text><text x="35" y="54" font-size="12">Eight-pole systems, zero initial memory, bounded input [0,1]. 512-lag exact lower bound; no hardware measurements.</text>`];
for(let p=0;p<2;p++){
const left=70+p*410,top=94,base=390,ww=345;let y=v=>base-(Math.log10(Math.max(v,1e-5))+5)/7*(base-top);
a.push(`<text x="${left}" y="78" font-size="14" font-weight="bold">${p===0?"Analytical upper bound":"Computed worst-case lower bound"}</text>`);
for(let e=-5;e<=2;e++){let yy=y(10**e);a.push(`<path d="M${left} ${yy}h${ww}" stroke="#d7dfe4"/><text x="${left-7}" y="${yy+4}" text-anchor="end" font-size="10">10^${e}</text>`);}
for(let i=0;i<4;i++){let name=o.cases[i][0];for(let j=0;j<3;j++){let k=[2,4,6][j];for(let m=0;m<2;m++){let r=o.rows.find(v=>v.name===name&&v.k===k&&v.method===["optimal","greedy"][m]);let xx=left+5+i*86+j*25+m*10,yy=y(p===0?r.cert:r.lower);a.push(`<rect x="${xx}" y="${yy}" width="9" height="${base-yy}" fill="${colors[m]}"/>`);}a.push(`<text x="${left+15+i*86+j*25}" y="404" font-size="9" text-anchor="middle">${k}</text>`);}
a.push(`<text x="${left+40+i*86}" y="419" font-size="10" text-anchor="middle">${labels[i].split(" ")[0]}</text>`);}
}
a.push(`<text x="430" y="440" text-anchor="middle" font-size="12">Retained memory slots (2, 4, 6)</text><rect x="245" y="456" width="12" height="12" fill="${colors[0]}"/><text x="262" y="467" font-size="12">Bound-optimal partition</text><rect x="454" y="456" width="12" height="12" fill="${colors[1]}"/><text x="471" y="467" font-size="12">Nearest-gap greedy</text></g></svg>\n`);return a.join("\n");
}
module.exports=plot;
if(require.main===module) process.stdout.write(plot(require("./results.json")));
