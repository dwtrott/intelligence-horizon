// Node: node report.cjs blimp.csv output-directory
function report(r,csv){
 const {forecasts,...summary}=r, names=r.pooled.map(x=>x.name);
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const steps=[128,256,512,1000,2000,4000,8000,16000,32000,64000,128000];
 const lookup=new Map(), key=(s,p,t,j)=>[s,p,t,j].join('/');
 const index=new Map(r.tasks.map((x,j)=>[x,j]));
 for(const l of csv.trim().split(/\r?\n/).slice(1)){const [model,step,task,a,b,k]=l.split(','),v=Math.max(0,Number(k));lookup.set(key(Number(model.match(/-(\d+)m$/)[1]),a+':'+b,Number(step.slice(4)),index.get(task)),v/(1+v))}
 const probabilities=new Map();for(const s of r.sizes)for(const p of r.pairs)for(const o of r.origins){let n=0,e=0;const i=steps.indexOf(o);for(const z of r.sizes)if(z!==s)for(const pair of r.pairs)if(pair.split(':').every(v=>!p.split(':').includes(v)))for(let j=0;j<r.tasks.length;j++){const x=lookup.get(key(z,pair,steps[i-1],j)),y=lookup.get(key(z,pair,o,j));n++;e+=Math.abs(y-x)>=r.threshold}probabilities.set([s,p,o].join('/'),(e+.5)/(n+1))}
 function prevalence(a){return {brier:mean(a.map(v=>(v.event-probabilities.get([v.s,v.p,v.origin].join('/')))**2)),log:mean(a.map(v=>{let p=probabilities.get([v.s,v.p,v.origin].join('/'));return -Math.log(v.event?p:1-p)}))}}
 summary.secondaryPrevalence={pooled:prevalence(forecasts),bySize:r.sizes.map(s=>({s,...prevalence(forecasts.filter(v=>v.s===s))}))};
 const metrics=['mse','brier','log'];let rand=7611;const rng=()=>((rand=(Math.imul(rand,1664525)+1013904223)>>>0)/4294967296);
 summary.secondaryBootstrap={};for(const comp of [3,4])for(const metric of metrics){let vals=[];for(let t=0;t<4000;t++){let x=0;for(let i=0;i<5;i++){const z=r.bySize[Math.floor(rng()*5)].scores;x+=z[comp][metric]-z[5][metric]}vals.push(x/5)}vals.sort((a,b)=>a-b);summary.secondaryBootstrap[names[comp]+'-'+metric]=[vals[100],vals[3899]]}
 const folds=[];for(const s of r.sizes)for(const p of r.pairs)for(const o of r.origins){const a=forecasts.filter(v=>v.s===s&&v.p===p&&v.origin===o);folds.push({s,p,o,n:a.length,events:a.reduce((t,v)=>t+v.event,0),prevalence:prevalence(a),scores:names.map((name,k)=>({name,mse:mean(a.map(v=>(v.y-v.pred[k])**2)),brier:mean(a.map(v=>(v.event-v.prob[k])**2)),log:mean(a.map(v=>-Math.log(v.event?v.prob[k]:1-v.prob[k])))}))})}
 const KL=(p,q)=>p*Math.log(p/q)+(1-p)*Math.log((1-p)/(1-q));
 const toy=[];for(const gain of [.8,1,1.2]){let a=.03,b=-.02,c=a,d=b;for(let t=0;t<=60;t++){toy.push({gain,t,a,b,c,d,plus:KL((1+a)/2,(1+b)/2),minus:KL((1+c)/2,(1+d)/2)});[a,b,c,d]=[Math.tanh(gain*a),Math.tanh(gain*b),-Math.tanh(gain*c),-Math.tanh(gain*d)]}}
 summary.toy={maxKLDiscrepancy:Math.max(...toy.map(v=>Math.abs(v.plus-v.minus))),gains:[.8,1,1.2],steps:61};
 const W=1120,H=760,parts=['<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#20242b">'];
 const txt=(x,y,t,size=15,anchor='start')=>parts.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+size+'">'+t+'</text>');
 const line=(x,y,X,Y,stroke='#c4c8ce',w=1,dash='')=>parts.push('<line x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'" stroke="'+stroke+'" stroke-width="'+w+'" '+(dash?'stroke-dasharray="'+dash+'"':'')+'/>');
 const rect=(x,y,w,h,c)=>parts.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>');
 const colors=['#a7adb5','#a7adb5','#a7adb5','#386cb0','#7b9b7c','#d46b3b'];
 txt(35,34,'Held-size, disjoint-seed-pair BLiMP disagreement forecasts',24);
 txt(35,57,'13,400 observed targets; forecast of directional KL, not accuracy or causal intelligence',14);
 const labels=['Persistence','History mean','Task drift','Own-state','Aggregate','Mixed'];
 function bars(x,y,w,h,metric,title){txt(x,y,title,17);const max=Math.max(...r.pooled.map(v=>v[metric]),metric==='log'?summary.secondaryPrevalence.pooled.log:0)*1.1;for(let i=0;i<6;i++){const yy=y+20+i*29;txt(x,yy+15,labels[i],13);rect(x+123,yy,(w-175)*r.pooled[i][metric]/max,19,colors[i]);txt(x+128+(w-175)*r.pooled[i][metric]/max,yy+15,metric==='mse'?(r.pooled[i][metric]*1000).toFixed(3):r.pooled[i][metric].toFixed(3),12)}if(metric==='log'){const yy=y+194;txt(x,yy+15,'Prevalence',13);rect(x+123,yy,(w-175)*summary.secondaryPrevalence.pooled.log/max,19,'#a7adb5');txt(x+128+(w-175)*summary.secondaryPrevalence.pooled.log/max,yy+15,summary.secondaryPrevalence.pooled.log.toFixed(3),12)}}
 bars(35,94,505,235,'mse','A. Point MSE × 1,000 (lower is better)');bars(590,94,495,235,'log','B. Large-change log loss (lower is better)');
 txt(35,344,'C. Mixed minus own-state MSE by model size (× 1,000)',17);const mid=155,xx0=35+mid,scale=6500;line(xx0,360,xx0,523,'#737b85',1);r.bySize.forEach((z,i)=>{let v=(z.scores[5].mse-z.scores[3].mse)*1000,yy=367+i*29;txt(35,yy+14,z.s+'M',13);rect(xx0+Math.min(0,v*scale),yy,Math.abs(v*scale),18,v>0?'#d46b3b':'#386cb0');txt(xx0+(v>0?v*scale+6:v*scale-6),yy+14,v.toFixed(4),12,v>0?'start':'end')});
 txt(590,344,'D. Same KL, different dynamical multiplier (k = 1.2)',17);const a=toy.filter(v=>v.gain===1.2),px=t=>617+t/60*445,py=v=>490-v*103;line(617,490,1062,490);line(617,377,617,603);for(const [k,col,dash] of [['a','#386cb0',''],['c','#d46b3b','']])parts.push('<polyline fill="none" stroke="'+col+'" stroke-width="2" points="'+a.map(v=>px(v.t)+','+py(v[k])).join(' ')+'"/>');
 txt(617,623,'Blue: +tanh; orange: −tanh. Seed probabilities complement on odd steps.',12);
 const m=Math.max(...a.map(v=>v.plus));const ky=v=>700-v/m*58;line(617,700,1062,700);parts.push('<polyline fill="none" stroke="#386cb0" stroke-width="3" points="'+a.map(v=>px(v.t)+','+ky(v.plus)).join(' ')+'"/>');parts.push('<polyline fill="none" stroke="#d46b3b" stroke-width="1.5" stroke-dasharray="5 4" points="'+a.map(v=>px(v.t)+','+ky(v.minus)).join(' ')+'"/>');txt(617,720,'Identical directional KL (curves overlap), different stability mechanisms.',12);txt(35,724,'Caution: shared seed pairs, models, and linguistic tasks are dependent.',13);parts.push('</g></svg>');
 return {summary,folds,toy,svg:parts.join('\n')};
}
if(typeof module!=='undefined')module.exports={report};
if(typeof require!=='undefined'&&typeof module!=='undefined'&&require.main===module){const fs=require('fs'),path=require('path'),input=fs.readFileSync(process.argv[2],'utf8'),r=require('./run.cjs').run(input),out=report(r,input),dir=process.argv[3];fs.mkdirSync(dir,{recursive:true});for(const k of ['summary','folds','toy'])fs.writeFileSync(path.join(dir,k+'.json'),JSON.stringify(out[k],null,2)+'\n');fs.writeFileSync(path.join(dir,'summary.svg'),out.svg);}
