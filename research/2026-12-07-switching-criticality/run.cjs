function run(folds){
 const sizes=[...new Set(folds.map(f=>f.s))].sort((a,b)=>a-b), seeds=[...new Set(folds.flatMap(f=>f.p.split(":")))].sort(), origins=[...new Set(folds.map(f=>f.o))].sort((a,b)=>a-b), pairs=[...new Set(folds.map(f=>f.p))].sort();
 if(folds.length!==200||sizes.length!==5||seeds.length!==5||origins.length!==4||pairs.length!==10||new Set(folds.map(f=>[f.s,f.p,f.o].join("/"))).size!==200||folds.some(f=>f.n!==67))throw Error("panel mismatch");
 const comparators=["common","proxy","persistence","historical","prevalence"],metrics=["mse","brier","log"];
 function score(fs){
  const n=fs.reduce((s,f)=>s+f.n,0), scores={};
  for(const c of comparators)for(const m of metrics){
   if(c==="prevalence"&&m==="mse")continue;
   const key=c+"_"+m;
   scores[key]=fs.reduce((s,f)=>s+f.n*((c==="prevalence"?f.prevalence:f.scores.find(v=>v.name===c))[m]-f.scores.find(v=>v.name==="mixed")[m]),0)/n;
  }
  return {n,folds:fs.length,events:fs.reduce((s,f)=>s+f.events,0),scores};
 }
 const full=score(folds), deletion=[], matchings=[];
 for(const s of sizes)for(const seed of seeds)for(const o of origins){
  const fs=folds.filter(f=>f.s!==s&&!f.p.split(":").includes(seed)&&f.o!==o);
  deletion.push({size:s,seed,origin:o,...score(fs)});
 }
 for(let i=0;i<pairs.length;i++)for(let j=i+1;j<pairs.length;j++){
  if(pairs[i].split(":").some(x=>pairs[j].split(":").includes(x)))continue;
  matchings.push({pairs:[pairs[i],pairs[j]],...score(folds.filter(f=>f.p===pairs[i]||f.p===pairs[j]))});
 }
 if(deletion.length!==100||matchings.length!==15||deletion.some(r=>r.folds!==72)||matchings.some(r=>r.folds!==40))throw Error("partition mismatch");
 function summary(rows){return Object.fromEntries(Object.keys(full.scores).map(k=>{const v=rows.map(r=>r.scores[k]);return[k,{min:Math.min(...v),max:Math.max(...v),positive:v.filter(x=>x>0).length,total:v.length}]}));}
 const schedules={frozenA:t=>0,frozenB:t=>1,alternatingBA:t=>1-t%2,alternatingAB:t=>t%2,blocked:t=>Math.floor(t/2)%2};
 const trajectories=[];
 for(const a of [.6,.9,1,1.1,1.4])for(const [schedule,driver] of Object.entries(schedules)){
  let x=.01,y=0; const path=[{t:0,x,y}];for(let t=0;t<80;t++){[x,y]=driver(t)===0?[Math.tanh(a*y),0]:[0,Math.tanh(a*x)];path.push({t:t+1,x,y});}
  const h=1e-5, map=z=>Math.tanh(a*Math.tanh(a*z)), numerical=(map(h)-map(-h))/(2*h);
  trajectories.push({a,schedule,alternatingMultiplier:a*a,numericalMultiplier:numerical,derivativeError:Math.abs(numerical-a*a),path});
 }
 return {input:{sizes,seeds,origins,pairs,folds:folds.length},full,deletion,matchings,deletionSummary:summary(deletion),matchingSummary:summary(matchings),trajectories};
}
function plot(r){
 const W=960,H=500, x0=70,x1=465,y0=65,y1=420, a0=550,a1=920;
 const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;");
 const p=[`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#222" font-size="13">`];
 const line=(x,y,X,Y,stroke="#aaa",sw=1)=>p.push(`<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${stroke}" stroke-width="${sw}"/>`);
 const txt=(x,y,s,anchor="start")=>p.push(`<text x="${x}" y="${y}" text-anchor="${anchor}">${esc(s)}</text>`);
 txt(x0,26,"A. Alternating driver: nonlinear trajectory norm");
 for(let i=0;i<=5;i++){let v=i/5,y=y1-v*(y1-y0);line(x0,y,x1,y,"#ddd");txt(x0-9,y+4,v.toFixed(1),"end");}
 for(let t=0;t<=80;t+=20){let x=x0+t/80*(x1-x0);txt(x,y1+20,t,"middle");}
 const colors=["#0072b2","#56b4e9","#777","#e69f00","#d55e00"];
 r.trajectories.filter(q=>q.schedule==="alternatingBA").forEach((q,i)=>{
 const d=q.path.map((z,j)=>`${j?"L":"M"}${x0+z.t/80*(x1-x0)},${y1-Math.hypot(z.x,z.y)*(y1-y0)}`).join(" ");
 p.push(`<path d="${d}" stroke="${colors[i]}" stroke-width="2.4" fill="none"/>`);line(x0+6+i*77,48,x0+22+i*77,48,colors[i],3);txt(x0+25+i*77,52,q.a);
 });
 txt((x0+x1)/2,465,"Update","middle");txt(a0,26,"B. Held-out log-loss advantage: sensitivity ranges");
 const keys=["common_log","proxy_log","persistence_log","historical_log","prevalence_log"];
 const values=keys.flatMap(k=>[r.deletionSummary[k].min,r.deletionSummary[k].max,r.matchingSummary[k].min,r.matchingSummary[k].max,0]);
 const lo=Math.min(...values),hi=Math.max(...values), pad=(hi-lo)*.06, xmin=lo-pad,xmax=hi+pad;
 const sx=v=>a0+(v-xmin)/(xmax-xmin)*(a1-a0);
 for(let j=0;j<=5;j++){const v=xmin+(xmax-xmin)*j/5;line(sx(v),y0,sx(v),y1,"#ddd");txt(sx(v),y1+20,v.toFixed(3),"middle");}line(sx(0),y0,sx(0),y1,"#333",1.5);
 keys.forEach((k,i)=>{const y=90+i*65;txt(a0,y-13,k.replace("_log",""));for(const [j,ss] of [r.deletionSummary,r.matchingSummary].entries()){let a=ss[k];line(sx(a.min),y+j*13,sx(a.max),y+j*13,j===0?"#0072b2":"#d55e00",4);}p.push(`<circle cx="${sx(r.full.scores[k])}" cy="${y+6}" r="4" fill="#222"/>`);});
 line(a0,48,a0+20,48,"#0072b2",4);txt(a0+25,52,"Joint deletion");line(a0+127,48,a0+147,48,"#d55e00",4);txt(a0+152,52,"Disjoint pairs");
 txt((a0+a1)/2,465,"Comparator minus mixed (positive favors mixed)","middle");p.push("</g></svg>");return p.join("\n");
}
module.exports={run,plot};
if(require.main===module){const fs=require("node:fs");const input=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));const r=run(input);fs.writeFileSync("results.json",JSON.stringify(r,null,2)+"\n");fs.writeFileSync("summary.svg",plot(r)+"\n");}
