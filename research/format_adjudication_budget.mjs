import fs from 'node:fs';
function audit(d) {
  const assert=(b,m)=>{if(!b)throw Error(m)};
  const weights={v:{w:[26,-27,-40,-13,54],den:70},a:{w:[2,-1,-2,-1,2],den:7}};
  const out={input_blob:"b4bb197ec30508b0493204a65f6aebcb11e7feb6",arms:{}};
  for(const [name,arm] of Object.entries(d.arms)){
    const c=arm.checkpoints.map(r=>({step:r.step,n:r.n,y:Math.round(r.n*r.y),u:r.n-Math.round(r.n*r.c)}));
    assert(c.length===13&&c.every((r,i)=>r.n===500&&r.step===25*i&&r.u>=0&&r.y+r.u<=r.n),"coordinates/counts");
    const m=c.map(r=>r.u),total=m.reduce((s,x)=>s+x,0), windows=[], gain={v:c.map(()=>0),a:c.map(()=>0)};
    for(let i=4;i<c.length;i++){
      const window={step:c[i].step};
      for(const [k,{w,den}] of Object.entries(weights)){
        let L=0,U=0,strict=0;const units=[];
        for(let j=0;j<5;j++){
          const x=c[i-4+j],a=w[j];strict+=a*x.y;
          L+=a*x.y+Math.min(0,a*x.u);U+=a*x.y+Math.max(0,a*x.u);
          gain[k][i-4+j]+=Math.abs(a);
          for(let n=0;n<x.u;n++)units.push(Math.abs(a));
        }
        units.sort((a,b)=>b-a);
        assert(units.reduce((a,b)=>a+b,0)===U-L,"width");
        function minBudget(threshold){
          let s=0;
          if(s>threshold)return 0;
          for(let n=0;n<units.length;n++){
            const prev=s;s+=units[n];
            if(s>threshold){assert(prev<=threshold,"minimality");return n+1}
          }
          return null;
        }
        const pos=minBudget(-L),neg=minBudget(U);
        window[k]={strict:strict/(den*500),bounds:[L/(den*500),U/(den*500)],positive_best_case:pos,negative_best_case:neg,unknown_count:units.length};
      }
      windows.push(window);
    }
    const width=(k,alloc)=>gain[k].reduce((s,g,i)=>s+g*(m[i]-alloc[i]),0)/(weights[k].den*500);
    const zero=m.map(()=>0),initial={v:width("v",zero),a:width("a",zero)};
    const plans={};
    for(const mode of ["v","a","joint","chronological"]){
      const score=c.map((_,i)=>mode==="v"?gain.v[i]:mode==="a"?gain.a[i]:mode==="joint"?gain.v[i]+10*gain.a[i]:-i);
      const order=c.map((_,i)=>i).sort((a,b)=>score[b]-score[a]||a-b);
      plans[mode]=[50,100,250,500,1000,total].filter((x,i,a)=>a.indexOf(x)===i).map(requested=>{
        const budget=Math.min(requested,total),alloc=m.map(()=>0);let left=budget;
        for(const i of order){alloc[i]=Math.min(left,m[i]);left-=alloc[i]}
        assert(left===0&&alloc.every((v,i)=>v<=m[i]),"capacity");
        const remaining={v:width("v",alloc),a:width("a",alloc)};
        for(const k of ["v","a"]){
          const delta=gain[k].reduce((s,g,i)=>s+g*alloc[i],0)/(weights[k].den*500);
          assert(Math.abs(initial[k]-remaining[k]-delta)<1e-12,"width accounting");
        }
        if(mode!=="chronological"){
          for(let i=0;i<c.length;i++)for(let j=0;j<c.length;j++)
            if(alloc[i]>0&&alloc[j]<m[j])assert(score[i]>=score[j],"exchange optimality");
        }
        return {requested,budget,alloc,remaining,reduction:{v:1-remaining.v/initial.v,a:1-remaining.a/initial.a,joint:1-(remaining.v+remaining.a)/(initial.v+initial.a)}};
      });
    }
    const summarize=k=>{
      const vals=windows.map(w=>Math.min(w[k].positive_best_case??Infinity,w[k].negative_best_case??Infinity)).sort((a,b)=>a-b);
      const strict=windows.map(w=>w[k].strict>=0?w[k].positive_best_case:w[k].negative_best_case);
      return {any_sign_best_case_min:vals[0],median:vals[4],max:vals[8],strict_sign_best_case:strict};
    };
    out.arms[name]={total_unknown:total,checkpoints:c,weights_per_checkpoint:gain,initial_width:initial,windows,summary:{v:summarize("v"),a:summarize("a")},plans};
  }
  return out;
}
const d=JSON.parse(fs.readFileSync(process.argv[2]??'results/llama_format_trajectory.json','utf8'));
console.log(JSON.stringify(audit(d),null,2));
