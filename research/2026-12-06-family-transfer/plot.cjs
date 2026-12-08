function plot(s){
const methods=["persistence","history","pooled","common","proxy","compact","full"],names=["Persistence","Own history","Pooled history","Own-state","Aggregate proxy","Compact nonlinear","Full nonlinear"],colors=["#969696","#969696","#969696","#0072B2","#969696","#009E73","#D55E00"];
const w=960,h=640,p=[];
const add=x=>p.push(x),txt=(x,y,t,opts="")=>add('<text x="'+x+'" y="'+y+'" '+opts+'>'+t+'</text>');
add('<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" font-size="13" fill="#202020">');
txt(30,32,"DataDecide: recipe-family holdouts and separate temporal calibration",'font-size="21" font-weight="bold"');
txt(30,53,"3,091 paired-contrast targets; 80 large changes; 4 heuristic recipe families",'fill="#555"');
txt(30,85,"A   Point prediction (pooled MSE × 10⁷)",'font-weight="bold" font-size="15"');
txt(505,85,"B   Event log loss (pooled)",'font-weight="bold" font-size="15"');
const xm=183,xe=660,bw=235,maxM=6,maxE=.12;
methods.forEach((k,i)=>{const y=108+i*32;txt(30,y+14,names[i]);const m=s.pooled[k].mse*1e7;add('<rect x="'+xm+'" y="'+y+'" width="'+m/maxM*bw+'" height="20" fill="'+colors[i]+'"/>');txt(xm+m/maxM*bw+5,y+14,m.toFixed(2),'font-size="12"');
txt(505,y+14,names[i]);const e=s.pooled[k].logloss;add('<rect x="'+xe+'" y="'+y+'" width="'+e/maxE*bw+'" height="20" fill="'+colors[i]+'"/>');txt(xe+e/maxE*bw+5,y+14,e.toFixed(3),'font-size="12"');});
const px=xe+s.pooled.prevalence.logloss/maxE*bw;add('<path d="M'+px+' 101 V329" stroke="#333" stroke-dasharray="4 3" fill="none"/>');txt(505,347,"Dashed: calibration event prevalence",'font-size="12" fill="#555"');
txt(30,347,"Lower is better in both panels",'font-size="12" fill="#555"');
txt(30,392,"C   Excess MSE relative to own-state model, by held family (× 10⁷)",'font-weight="bold" font-size="15"');
const fam=Object.entries(s.families), x0=205,b=610, top=420;
for(let j=0;j<=4;j++){const x=x0+j/4*b;add('<path d="M'+x+' '+top+' V584" stroke="#ddd"/>');txt(x,601,j.toFixed(0),'text-anchor="middle" font-size="12"')}
fam.forEach(([k,v],i)=>{const y=top+i*40;txt(30,y+18,k+" (n="+v.n+")");for(const [j,method,c] of [[0,"compact","#009E73"],[1,"full","#D55E00"]]){const x=(v.score[method].mse-v.score.common.mse)*1e7;add('<rect x="'+x0+'" y="'+(y+2+j*15)+'" width="'+x/4*b+'" height="12" fill="'+c+'"/>');txt(x0+x/4*b+6,y+12+j*15,x.toFixed(2),'font-size="11"')}});
add('<rect x="30" y="615" width="12" height="12" fill="#009E73"/>');txt(48,625,"Compact nonlinear (36 features)");add('<rect x="290" y="615" width="12" height="12" fill="#D55E00"/>');txt(308,625,"Full nonlinear (144 features)");txt(600,625,"Own-state: 24 features",'fill="#555"');add("</g></svg>");return p.join("\n")+"\n";
}
module.exports=plot;
if(require.main===module){const fs=require("node:fs");fs.writeFileSync(process.argv[3]||"summary.svg",plot(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))))}
