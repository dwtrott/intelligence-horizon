import fs from 'node:fs';
function audit(d){
  const assert=(x,m)=>{if(!x)throw Error(m)};
  // Exact integer-weight coefficients from (X'X)^-1 X' for x=-4,...,0.
  const weights={v:{w:[26,-27,-40,-13,54],den:70},a:{w:[2,-1,-2,-1,2],den:7}};
  const loss=(y,p)=>-y*Math.log(p)-(1-y)*Math.log1p(-p);
  function range(w,lo,hi){
    const l=w.reduce((s,x,i)=>s+x*(x>=0?lo[i]:hi[i]),0);
    const h=w.reduce((s,x,i)=>s+x*(x>=0?hi[i]:lo[i]),0);
    let corners=[];
    for(let k=0;k<32;k++)corners.push(w.reduce((s,x,i)=>s+x*((k>>i)&1?hi[i]:lo[i]),0));
    assert(l===Math.min(...corners)&&h===Math.max(...corners),"corner extremum");
    return [l,h];
  }
  const arms={};let checks=0;
  for(const [arm,a] of Object.entries(d.arms)){
    const windows=[];
    for(let i=4;i<a.checkpoints.length;i++){
      const hist=a.checkpoints.slice(i-4,i+1),row=a.derivatives.find(r=>r.step===hist[4].step);
      assert(hist.every((r,j)=>r.step===hist[0].step+25*j),"spacing");
      const lo=hist.map(r=>Math.round(r.y*r.n)),hi=hist.map(r=>Math.round((r.y+1-r.c)*r.n));
      const est={};
      for(const [name,{w,den}] of Object.entries(weights)){
        const n=hist[0].n,div=den*n,strict=w.reduce((s,x,j)=>s+x*lo[j],0)/div;
        assert(Math.abs(strict-row.strict[name==="v"?1:2])<1e-12,"reconstruct strict derivative");
        const [l,h]=range(w,lo,hi).map(x=>x/div);
        assert(l-1e-12<=strict&&strict<=h+1e-12,"strict feasible");
        est[name]={strict,bounds:[l,h],sign_identified:l>0?"positive":h<0?"negative":"no"};
        checks++;
      }
      windows.push({step:hist[4].step,...est});
    }
    arms[arm]={windows,sign_counts:Object.fromEntries(Object.keys(weights).map(k=>[k,windows.filter(r=>r[k].sign_identified!=="no").length]))};
  }
  const comparisons={};
  for(const horizon of ["25","50"]){
    const records=Object.values(d.arms).flatMap(a=>a.forecasts[horizon].rows.map(r=>({r,b:a.checkpoints.find(x=>x.step===r.dest).bounds})));
    comparisons[horizon]={};
    for(const name of ["mean3","product_mean3","mean5","product_mean5"]){
      let strict=0,lo=0,hi=0;
      for(const {r,b} of records){
        const delta=y=>loss(y,r.pred.persistence)-loss(y,r.pred[name]);
        strict+=delta(r.y);lo+=Math.min(...b.map(delta));hi+=Math.max(...b.map(delta));
      }
      comparisons[horizon][name]={n:records.length,strict_improvement:strict/records.length,format_neutral_outcome_improvement_bounds:[lo/records.length,hi/records.length]};
    }
  }
  return {weights,checks,arms,comparisons};
}
const d=JSON.parse(fs.readFileSync(process.argv[2]??'results/llama_format_trajectory.json','utf8'));
console.log(JSON.stringify(audit(d),null,2));
