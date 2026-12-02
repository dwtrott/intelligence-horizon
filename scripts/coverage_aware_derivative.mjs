import {readFileSync} from 'node:fs';
function analyze(data) {
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  const norm=a=>Math.sqrt(dot(a,a));
  function solve(A,b) {
    let m=A.map((r,i)=>[...r,b[i]]),n=b.length;
    for(let k=0;k<n;k++){
      let j=k;for(let i=k+1;i<n;i++)if(Math.abs(m[i][k])>Math.abs(m[j][k]))j=i;
      if(Math.abs(m[j][k])<1e-12)throw Error("singular");
      [m[k],m[j]]=[m[j],m[k]];
      let p=m[k][k];m[k]=m[k].map(v=>v/p);
      for(let i=0;i<n;i++)if(i!==k){let q=m[i][k];m[i]=m[i].map((v,h)=>v-q*m[k][h]);}
    }
    return m.map(r=>r[n]);
  }
  const triples=n=>{let a=[];for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)for(let k=j+1;k<n;k++)a.push([i,j,k]);return a;};
  function interval(w,l,u,x,M){
    let lower=0,upper=0;w.forEach((v,i)=>{lower+=v*(v>=0?l[i]:u[i]);upper+=v*(v>=0?u[i]:l[i]);});
    let bias=M/6*w.reduce((s,v,i)=>s+Math.abs(v*x[i]**3),0);
    return {lower:lower-bias,upper:upper+bias,width:upper-lower+2*bias,sign:lower-bias>1e-10?1:upper+bias< -1e-10?-1:0,noise_norm:norm(w),bias_bound:bias,weights:w};
  }
  let rows=[],quad=[],maxMomentError=0,maxDualGap=0;
  for(const [arm,a] of Object.entries(data.arms)){
    if(a.checkpoints.length!==13)throw Error("checkpoint count");
    for(let i=4;i<a.checkpoints.length;i++){
      const c=a.checkpoints.slice(i-4,i+1),origin=c[4].step,x=c.map(r=>(r.step-origin)/25),l=c.map(r=>r.bounds[0]),u=c.map(r=>r.bounds[1]);
      if(x.some((v,i)=>i&&v<=x[i-1])||l.some((v,i)=>v<0||v>u[i]||u[i]>1+1e-10)||c.some(r=>r.n!==500))throw Error("invalid inputs");
      const A=[x.map(()=>1),x,x.map(v=>v*v)],combos=triples(5);
      const gram=A.map(r=>A.map(s=>dot(r,s)));
      let vertices=[];
      for(const idx of combos)for(let mask=0;mask<8;mask++){
        const beta=solve(idx.map(j=>[1,x[j],x[j]**2]),idx.map((j,k)=>(mask>>k)&1?u[j]:l[j]));
        if(x.every((v,j)=>{let y=dot([1,v,v*v],beta);return y>=l[j]-1e-10&&y<=u[j]+1e-10;}))vertices.push(beta);
      }
      let q={arm,origin,vertices:vertices.length};
      for(const order of [1,2]){
        const t=order===1?[0,1,0]:[0,0,2];
        const coeff=solve(gram,t),ols=x.map((v,j)=>dot(A.map(r=>r[j]),coeff));
        const candidates=combos.map(idx=>{const part=solve(A.map(r=>idx.map(j=>r[j])),t);return x.map((_,j)=>idx.includes(j)?part[idx.indexOf(j)]:0)});
        for(const M of [0,.005,.02,.1]){
          const base=interval(ols,l,u,x,M);
          let best=candidates.map(w=>interval(w,l,u,x,M)).sort((a,b)=>a.width-b.width||a.noise_norm-b.noise_norm)[0];
          const d=x.map((v,j)=>u[j]-l[j]+M/3*Math.abs(v)**3);
          // LP dual certificate: maximize t·lambda subject to |A^T lambda|<=d.
          let dual=-Infinity;
          for(const idx of combos)for(let mask=0;mask<8;mask++){
            const lambda=solve(idx.map(j=>A.map(r=>r[j])),idx.map((j,k)=>((mask>>k)&1?1:-1)*d[j]));
            if(x.every((_,j)=>Math.abs(dot(A.map(r=>r[j]),lambda))<=d[j]+1e-10))dual=Math.max(dual,dot(t,lambda));
          }
          if(!Number.isFinite(dual)||Math.abs(dual-best.width)>1e-9)throw Error("LP dual verification failed");
          maxDualGap=Math.max(maxDualGap,Math.abs(dual-best.width));
          for(const w of [ols,best.weights])maxMomentError=Math.max(maxMomentError,...A.map((r,j)=>Math.abs(dot(r,w)-t[j])));
          rows.push({arm,origin,order,M,ols:base,minimax:best,dual});
        }
        const v=vertices.map(b=>dot(t,b));
        q["order"+order]=v.length?{lower:Math.min(...v),upper:Math.max(...v),sign:Math.min(...v)>1e-10?1:Math.max(...v)<-1e-10?-1:0}:null;
      }
      quad.push(q);
    }
  }
  const summary=[];
  for(const arm of [...Object.keys(data.arms),"pooled"])for(const order of [1,2])for(const M of [0,.005,.02,.1]){
    const r=rows.filter(v=>(arm==="pooled"||v.arm===arm)&&v.order===order&&v.M===M);
    const sum=(k,p)=>r.reduce((s,v)=>s+v[k][p],0);
    summary.push({arm,order,M,n:r.length,ols_width:sum("ols","width"),minimax_width:sum("minimax","width"),relative_width_reduction:1-sum("minimax","width")/sum("ols","width"),ols_signs:r.filter(v=>v.ols.sign).length,minimax_signs:r.filter(v=>v.minimax.sign).length,mean_noise_norm_ratio:sum("minimax","noise_norm")/sum("ols","noise_norm"),max_noise_norm_ratio:Math.max(...r.map(v=>v.minimax.noise_norm/v.ols.noise_norm))});
  }
  return {source_blob:"b4bb197ec30508b0493204a65f6aebcb11e7feb6",rows,summary,quadratic_feasibility:quad,checks:{maxMomentError,maxDualGap,n_lp:rows.length,feasible_quadratic:quad.filter(q=>q.vertices).length,quadratic_velocity_signs:quad.filter(q=>q.order1?.sign).length,quadratic_acceleration_signs:quad.filter(q=>q.order2?.sign).length}};
}
const data=JSON.parse(readFileSync(process.argv[2]??'results/llama_format_trajectory.json','utf8'));
console.log(JSON.stringify(analyze(data),null,2));
