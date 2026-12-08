function experiment(){
 const systems=[[-.12,.07,.06,-.04,.03,-.02],[.08,-.13,-.04,.06,-.02,.03],[-.05,.05,.06,-.04,.03,-.02],[-.10,0,.05,0,-.02,0],[.05,.02,-.07,.04,.02,-.03]];
 const hs=[.04,.08,.12,.20],etas=[1e-8,1e-6,1e-4],sum=(a)=>a.reduce((s,v)=>s+v,0),mean=a=>sum(a)/a.length,clip=z=>Math.max(-.5,Math.min(.5,z));
 function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}}
 function trueNext(p,x,y,mu){let [a,b,d,e,f,g]=p;let X=x*x,Y=y*y;return x+x*(1-X)*(mu+a*X+b*Y+d*X*X+e*Y*Y+f*X*X*X+g*Y*Y*Y)}
 function observe(p,x,y,mu,eta,r){return [x,y,mu,trueNext(p,x,y,mu)+eta*(2*r()-1)]}
 function intervention(p,h,eta,r){return [observe(p,h,h,0,eta,r),observe(p,h,0,0,eta,r),observe(p,2*h,2*h,0,eta,r),observe(p,2*h,0,0,eta,r)]}
 function estimates(rows,h,eta){let z=rows.map(([x,y,mu,next])=>(next-x)/(x*x*x*(1-x*x))), r=(a,b)=>(4*a-b)/3, n=x=>eta/(x*x*x*(1-x*x)), e1=.14*(2*h)**2+.06*(2*h)**4, e2=.24*h**4;return {single:[z[2],z[2]-z[3]],rich:[r(z[0],z[2]),r(z[0]-z[1],z[2]-z[3])],radSingle:[e1+n(2*h),e1+2*n(2*h)],radRich:[e2+(4*n(h)+n(2*h))/3,e2+2*(4*n(h)+n(2*h))/3]}}
 const cert=[];let violations=0;
 for(let si=0;si<systems.length;si++)for(let h of hs)for(let eta of etas)for(let k=0;k<64;k++){
 let p=systems[si],truth=[p[0]+p[1],p[1]], rows=intervention(p,h,eta,rng(100000+si*10000+hs.indexOf(h)*1000+etas.indexOf(eta)*100+k)),est=estimates(rows,h,eta);
 let entry={si,h,eta,k,truth,rows,...est};cert.push(entry);
 for(let [m,rad] of [["single","radSingle"],["rich","radRich"]])for(let i=0;i<2;i++)if(Math.abs(est[m][i]-truth[i])>est[rad][i]+1e-10)violations++;
 }
 function features(x,y,idx){let X=x*x,Y=y*y,all=[X,Y,X*X,Y*Y];return idx.map(i=>x*(1-X)*all[i])}
 function fit(rows,idx){let n=idx.length,A=Array.from({length:n},()=>Array(n+1).fill(0));for(const [x,y,mu,z] of rows){let v=features(x,y,idx),target=z-x-x*(1-x*x)*mu;for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=v[i]*v[j];A[i][n]+=v[i]*target}}
 for(let i=0;i<n;i++)A[i][i]+=1e-9;
 for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[k][i]))k=j;[A[i],A[k]]=[A[k],A[i]];let d=A[i][i];for(let j=i;j<=n;j++)A[i][j]/=d;for(let k=0;k<n;k++)if(k!==i){let d=A[k][i];for(let j=i;j<=n;j++)A[k][j]-=d*A[i][j]}}let out=[0,0,0,0];idx.forEach((k,i)=>out[k]=A[i][n]);return out}
 function map(w,x,y,mu){let X=x*x,Y=y*y;return x+x*(1-X)*clip(mu+w[0]*X+w[1]*Y+w[2]*X*X+w[3]*Y*Y)}
 function rollout(fn,x,y,mu){let first;for(let t=0;t<12;t++){let z=fn(x,y,mu);y=.7*y+.3*x;x=z;if(t===0)first=x}return [first,x]}
 const models=["full","ordinary","derivative","null","persistence","historical"],trials=[];
 for(let si=0;si<systems.length;si++)for(let eta of [1e-4,1e-3])for(let k=0;k<24;k++){
 let p=systems[si],r=rng(200000+si*10000+(eta===1e-4?0:1000)+k),train=Array.from({length:160},()=>observe(p,1.8*r()-.9,1.8*r()-.9,[-.06,0,.06][Math.floor(3*r())],eta,r)),inter=intervention(p,.12,eta,r),es=estimates(inter,.12,eta);train.push(...inter);
 let coeff={full:fit(train,[0,1,2,3]),ordinary:fit(train,[0,1]),derivative:[es.rich[0]-es.rich[1],es.rich[1],0,0],null:fit(train,[0,2])},hist=mean(train.map(v=>v[3])),testR=rng(300000+si*10000+(eta===1e-4?0:1000)+k),test=Array.from({length:120},()=>[1.8*testR()-.9,1.8*testR()-.9,[-.08,.04,.08][Math.floor(3*testR())]]);
 // Forecasts computed before creating held-out labels.
 let pred=test.map(([x,y,mu])=>models.map(m=>m==="persistence"?[x,x]:m==="historical"?[hist,hist]:rollout((x,y,mu)=>map(coeff[m],x,y,mu),x,y,mu)));
 let actual=test.map(([x,y,mu])=>rollout((x,y,mu)=>trueNext(p,x,y,mu),x,y,mu));
 let scores={};models.forEach((m,j)=>{scores[m]={one:mean(actual.map((a,i)=>(a[0]-pred[i][j][0])**2)),end:mean(actual.map((a,i)=>(a[1]-pred[i][j][1])**2)),brier:mean(actual.map((a,i)=>((Math.abs(a[1]-test[i][0])>=.05?1:0)-(Math.abs(pred[i][j][1]-test[i][0])>=.05?1:0))**2))};if(coeff[m]){scores[m].cError=Math.abs(coeff[m][0]+coeff[m][1]-p[0]-p[1]);scores[m].bError=Math.abs(coeff[m][1]-p[1])}});
 trials.push({si,eta,k,coeff,hist,inter,scores});
 }
 let summary={certN:cert.length,violations,trialN:trials.length,heldoutN:trials.length*120,cert:{},byNoise:{},overall:{},groups:[],boot:{}};
 function certStats(rows){let res={};for(let [m,rad] of [["single","radSingle"],["rich","radRich"]]){res[m]=[0,1].map(i=>{let n=rows.filter(r=>Math.abs(r.truth[i])>1e-12).length,correct=0,wrong=0,zeroIssued=0,issued=0;for(let row of rows){let v=row[m][i],truth=row.truth[i];if(Math.abs(v)>row[rad][i]){issued++;if(Math.abs(truth)<1e-12)zeroIssued++;else if(Math.sign(v)===Math.sign(truth))correct++;else wrong++}}return {n,correct,wrong,zeroIssued,issued,mae:mean(rows.map(r=>Math.abs(r[m][i]-r.truth[i])))}})}return res}
 summary.cert=certStats(cert);for(let eta of etas)for(let h of hs)summary.byNoise[eta+"_"+h]=certStats(cert.filter(r=>r.eta===eta&&r.h===h));
 function stats(ts){let r={};for(let m of models){r[m]={};for(let key of Object.keys(ts[0].scores[m]))r[m][key]=mean(ts.map(t=>t.scores[m][key]))}return r}
 summary.overall=stats(trials);for(let si=0;si<5;si++)for(let eta of [1e-4,1e-3])summary.groups.push({si,eta,...stats(trials.filter(t=>t.si===si&&t.eta===eta))});
 // resample paired seeds within each system/noise cell; descriptive only
 let br=rng(56789);for(let other of ["full","ordinary","null"]){let draws=[];for(let b=0;b<1000;b++){let vals=[];for(let si=0;si<5;si++)for(let eta of [1e-4,1e-3]){let grp=trials.filter(t=>t.si===si&&t.eta===eta);for(let j=0;j<24;j++){let t=grp[Math.floor(br()*24)];vals.push(t.scores[other].end-t.scores.derivative.end)}}draws.push(mean(vals))}draws.sort((a,b)=>a-b);summary.boot[other]=[draws[25],draws[975]]}
 // Actual generated SVG, logarithmic scale
 let svg=['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="510" viewBox="0 0 850 510"><rect width="850" height="510" fill="white"/><g font-family="Arial,sans-serif" fill="#172b3e"><text x="35" y="34" font-size="22" font-weight="bold">Held-out 12-step endpoint error</text><text x="35" y="60" font-size="14">Constructed misspecified maps; 28,800 trajectories; lower is better</text>'];
 let vals=models.map(m=>summary.overall[m].end),lo=Math.floor(Math.log10(Math.min(...vals))),hi=Math.ceil(Math.log10(Math.max(...vals))),x0=220,W=580,px=v=>x0+W*(Math.log10(v)-lo)/(hi-lo);
 for(let l=lo;l<=hi;l++){let x=px(10**l);svg.push(`<path d="M${x} 90V430" stroke="#ddd"/><text x="${x}" y="455" text-anchor="middle" font-size="13">1e${l}</text>`)}
 models.forEach((m,i)=>{let y=115+i*53;svg.push(`<text x="35" y="${y+5}" font-size="15">${m}</text><path d="M${x0} ${y}H${px(vals[i])}" stroke="${m==="derivative"?"#0072b2":"#667784"}" stroke-width="15"/><circle cx="${px(vals[i])}" cy="${y}" r="7" fill="#183f60"/><text x="${Math.min(px(vals[i])+12,770)}" y="${y-11}" font-size="12">${vals[i].toExponential(3)}</text>`)});svg.push('<text x="510" y="485" font-size="14" text-anchor="middle">Mean squared error (log scale)</text></g></svg>');
 let svg2=['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="510"><rect width="850" height="510" fill="white"/><g font-family="Arial,sans-serif" fill="#172b3e"><text x="35" y="32" font-size="22" font-weight="bold">Effective cubic sign certificates</text><text x="35" y="55" font-size="14">Correct issued signs among 256 nonzero cases per condition</text>'];
 etas.forEach((eta,j)=>{let x=80+260*j;svg2.push(`<text x="${x+105}" y="85" text-anchor="middle" font-size="15">Noise ${eta}</text>`);for(let i=0;i<=4;i++)svg2.push(`<path d="M${x} ${410-i*75}h210" stroke="#ddd"/><text x="${x-6}" y="${414-i*75}" text-anchor="end" font-size="11">${i*25}%</text>`);hs.forEach((h,k)=>{let s=summary.byNoise[eta+"_"+h];["single","rich"].forEach((m,l)=>{let height=300*s[m][0].correct/s[m][0].n;svg2.push(`<rect x="${x+10+k*51+l*17}" y="${410-height}" width="15" height="${height}" fill="${l?"#0072b2":"#b06535"}"/>`)});svg2.push(`<text x="${x+25+k*51}" y="430" text-anchor="middle" font-size="12">${h}</text>`)});});svg2.push('<rect x="250" y="463" width="14" height="14" fill="#b06535"/><text x="270" y="475" font-size="13">Single amplitude</text><rect x="420" y="463" width="14" height="14" fill="#0072b2"/><text x="440" y="475" font-size="13">Richardson</text></g></svg>');
 return {summary,cert,trials,svg:svg.join(""),svg2:svg2.join("")};
}
module.exports=experiment;
if(require.main===module){const fs=require('fs');const r=experiment();for(const k of ['summary','cert','trials'])fs.writeFileSync(k+'.json',JSON.stringify(r[k],null,2)+'\n');fs.writeFileSync('forecast.svg',r.svg);fs.writeFileSync('certificates.svg',r.svg2);}
