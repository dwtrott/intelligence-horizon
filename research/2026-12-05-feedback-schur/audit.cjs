function audit(R){
 const avg=a=>a.reduce((s,x)=>s+x,0)/a.length,out={};
 for(const mode of ["fixed","nested"]){
 let rr=R.forecasts.filter(r=>r.design==="method"&&r.mode===mode),n=rr.filter(r=>r.predictor===(mode==="fixed"?"crossCubic":"nonlinear"));
 const possible=r=>{let l=Math.max(0,r.actual-r.sd/Math.sqrt(3)),u=Math.min(100,r.actual+r.sd/Math.sqrt(3)),min=l<=r.origin&&u>=r.origin?0:Math.min(Math.abs(l-r.origin),Math.abs(u-r.origin)),max=Math.max(Math.abs(l-r.origin),Math.abs(u-r.origin));return min>=5?[1]:max<5?[0]:[0,1]};
 let pairs={};for(const m of Object.keys(R.metrics.method_fixed).filter(m=>m!==n[0].predictor)){let b=rr.filter(r=>r.predictor===m),d=n.map((r,i)=>(b[i].point-r.actual)**2-(r.point-r.actual)**2),rad=avg(n.map((r,i)=>2*Math.abs(b[i].point-r.point)*r.sd/Math.sqrt(3))),mean=avg(d),del=[...new Set(n.map(r=>r.fold))].map(k=>avg(d.filter((_,i)=>n[i].fold!==k)));
 let ev={};for(const metric of ["brier","log"]){let loss=(p,y)=>metric==="brier"?(p-y)**2:-Math.log(y?p:1-p),ds=n.map((r,i)=>possible(r).map(y=>loss(b[i].pr,y)-loss(r.pr,y)));ev[metric]={difference:avg(n.map((r,i)=>loss(b[i].pr,r.event)-loss(r.pr,r.event))),range:[avg(ds.map(x=>Math.min(...x))),avg(ds.map(x=>Math.max(...x)))]}}
 pairs[m]={mse:{mean,delete:[Math.min(...del),Math.max(...del)],target:[mean-rad,mean+rad]},event:ev}}
 out[mode]={predictor:n[0].predictor,ambiguousEventCount:n.filter(r=>possible(r).length===2).length,pairs}
 }return out
}
module.exports={audit};
if(require.main===module){const fs=require("fs"),p=require("path");fs.writeFileSync(p.join(__dirname,"audit.json"),JSON.stringify(audit(JSON.parse(fs.readFileSync(p.join(__dirname,"results.json"),"utf8"))),null,2)+"\n")}
