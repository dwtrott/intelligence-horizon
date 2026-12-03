// Run: node scripts/crystal_independent_refit.mjs results/crystal_rounded_executed_archive.json results/crystal_independent_refit.json
import fs from 'node:fs';
const audit = function(archive) {
  const {train,test,metrics,improvements}=archive.result;
  const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  const clip=p=>Math.max(1e-5,Math.min(1-1e-5,p));
  const logit=p=>Math.log(clip(p)/(1-clip(p)));
  const expit=x=>1/(1+Math.exp(-x));
  const loss=(y,p)=>-y*Math.log(clip(p))-(1-y)*Math.log1p(-clip(p));
  const solve=(A,b)=>{
    let m=A.map((r,i)=>[...r,b[i]]),n=b.length;
    for(let j=0;j<n;j++){
      let k=j;for(let i=j+1;i<n;i++)if(Math.abs(m[i][j])>Math.abs(m[k][j]))k=i;
      [m[k],m[j]]=[m[j],m[k]];
      if(Math.abs(m[j][j])<1e-14)throw Error("singular");
      let d=m[j][j];for(let l=j;l<=n;l++)m[j][l]/=d;
      for(let i=0;i<n;i++)if(i!==j){let f=m[i][j];for(let l=j;l<=n;l++)m[i][l]-=f*m[j][l]}
    }
    return m.map(r=>r[n]);
  };
  if(train.length!==36||test.length!==23||Math.max(...train.map(r=>r.destination))>Math.min(...test.map(r=>r.origin)))throw Error("split");
  const out={scope:"retrospective independent optimizer and uncertainty audit; no new fit selection",fits:{},contrasts:{}};
  const predictions={persist:test.map(r=>r.persist),anchor:test.map(r=>r.anchor)};
  for(const [key,n] of Object.entries({history_step:5,static:9,velocity:11,acceleration:13})){
    const mu=Array.from({length:n},(_,j)=>mean(train.map(r=>r.x[j])));
    const sd=mu.map((m,j)=>Math.sqrt(mean(train.map(r=>(r.x[j]-m)**2)))||1).map(v=>v<1e-12?1:v);
    const row=r=>[1,...mu.map((m,j)=>(r.x[j]-m)/sd[j])];
    const X=train.map(row),p0=train.map(r=>logit(r.anchor)),y=train.map(r=>r.y);
    const pen=[.01,...mu.map(()=>.1)];
    let b=pen.map(()=>0),grad=Infinity,it=0;
    for(;it<50;it++){
      const p=X.map((x,i)=>expit(p0[i]+dot(x,b)));
      const g=b.map((v,j)=>mean(X.map((x,i)=>x[j]*(p[i]-y[i])))+pen[j]*v);
      grad=Math.sqrt(dot(g,g));if(grad<1e-12)break;
      const H=b.map((_,j)=>b.map((_,k)=>mean(X.map((x,i)=>x[j]*x[k]*p[i]*(1-p[i])))+(j===k?pen[j]:0)));
      const step=solve(H,g);b=b.map((v,j)=>v-step[j]);
    }
    if(grad>1e-10)throw Error("optimizer");
    const pp=test.map(r=>expit(logit(r.anchor)+dot(row(r),b)));predictions[key]=pp;
    const maxDiff=Math.max(...pp.map((p,i)=>Math.abs(p-test[i].predictions[key])));
    const logloss=mean(pp.map((p,i)=>loss(test[i].y,p)));
    const brier=mean(pp.map((p,i)=>p*p-2*p*test[i].y+test[i].y));
    const bias=mean(pp.map((p,i)=>p-test[i].y));
    if(maxDiff>1e-6||Math.abs(logloss-metrics[key].logloss)>1e-7)throw Error("archive divergence");
    out.fits[key]={iterations:it,grad,maxDiff,logloss,brier,bias,coef:b,predictions:pp};
  }
  // Independently seeded paired circular moving-block bootstrap, same block size;
  // larger Monte Carlo sample; report block lengths 2/4/8 as retrospective sensitivity.
  const L=Object.fromEntries(Object.entries(predictions).map(([k,pp])=>[k,pp.map((p,i)=>loss(test[i].y,p))]));
  let rng=987654321;const rand=()=>{rng^=rng<<13;rng^=rng>>>17;rng^=rng<<5;return(rng>>>0)/4294967296};
  const pairs=[["history_step","static"],["static","velocity"],["velocity","acceleration"],["persist","velocity"],["persist","acceleration"]];
  const q=(v,p)=>{let i=(v.length-1)*p,j=Math.floor(i);return v[j]+(v[Math.ceil(i)]-v[j])*(i-j)};
  for(const B of [2,4,8]){
    const N=50000,n=test.length,dist=pairs.map(()=>[]);
    const ds=pairs.map(([a,b])=>L[a].map((v,i)=>v-L[b][i]));
    for(let r=0;r<N;r++){
      const idx=[];while(idx.length<n){const s=Math.floor(rand()*n);for(let j=0;j<B&&idx.length<n;j++)idx.push((s+j)%n);}
      ds.forEach((d,k)=>dist[k].push(mean(idx.map(i=>d[i]))));
    }
    out.contrasts[B]=Object.fromEntries(pairs.map(([a,b],k)=>{let v=dist[k].sort((a,b)=>a-b);return[a+"-"+b,{mean:mean(ds[k]),interval:[q(v,.025),q(v,.975)],original_interval:improvements[a+"-"+b].interval}]}));
  }
  return out;
};
const a=audit(JSON.parse(fs.readFileSync(process.argv[2],'utf8')));
fs.writeFileSync(process.argv[3],JSON.stringify(a,null,2)+'\n');
