// Public model-card numeric tables; see protocols/llama_guided_math500_baselines.md.
const data = {
  "sourceDate": "2026-12-02",
  "base": "meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6",
  "n": 500,
  "steps": [
    0,
    25,
    50,
    75,
    100,
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
  ],
  "sources": [
    "https://huggingface.co/JaeWooShin/Llama-3.2-1B-few-gt-N64-u1-lam5-guided",
    "https://huggingface.co/JaeWooShin/Llama-3.2-1B-few-gt-N256-u1-lam5-guided",
    "https://huggingface.co/JaeWooShin/Llama-3.2-1B-few-gt-N256-u1-lam5-inverted-wronglabel",
    "https://huggingface.co/JaeWooShin/Llama-3.2-1B-few-gt-N512-u1-lam5-guided"
  ],
  "rows": [
    [
      64,
      "majority",
      0,
      [
        60,
        95,
        112,
        122,
        134,
        134,
        147,
        137,
        141,
        150,
        142,
        139,
        137
      ]
    ],
    [
      64,
      "format",
      0,
      [
        64,
        140,
        151,
        155,
        151,
        145,
        150,
        150,
        145,
        142,
        152,
        137,
        136
      ]
    ],
    [
      64,
      "wronglabel",
      0,
      [
        66,
        77,
        71,
        81,
        83,
        79,
        87,
        91,
        88,
        96,
        101,
        93,
        107
      ]
    ],
    [
      64,
      "inverted",
      0,
      [
        69,
        129,
        140,
        141,
        141,
        132,
        139,
        146,
        132,
        138,
        133,
        135,
        141
      ]
    ],
    [
      256,
      "majority",
      1,
      [
        75,
        101,
        113,
        127,
        133,
        129,
        146,
        139,
        137,
        138,
        133,
        147,
        132
      ]
    ],
    [
      256,
      "format",
      1,
      [
        64,
        134,
        126,
        137,
        147,
        148,
        141,
        144,
        149,
        148,
        153,
        153,
        149
      ]
    ],
    [
      256,
      "inverted",
      2,
      [
        67,
        129,
        143,
        145,
        136,
        148,
        141,
        151,
        148,
        143,
        146,
        148,
        149
      ]
    ],
    [
      256,
      "wronglabel",
      2,
      [
        71,
        74,
        69,
        83,
        88,
        71,
        86,
        93,
        93,
        99,
        91,
        98,
        97
      ]
    ],
    [
      512,
      "wronglabel",
      3,
      [
        62,
        80,
        74,
        74,
        83,
        82,
        87,
        77,
        87,
        87,
        97,
        93,
        92
      ]
    ],
    [
      512,
      "inverted",
      3,
      [
        61,
        132,
        143,
        143,
        145,
        146,
        142,
        144,
        139,
        145,
        140,
        140,
        132
      ]
    ]
  ]
};
function audit(data) {
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  const ck=(v,m)=>{if(!v)throw Error(m)};
  const clip=p=>Math.max(1e-6,Math.min(1-1e-6,p));
  const ll=(y,p)=>-y*Math.log(p)-(1-y)*Math.log1p(-p);
  function poly(t,y,h,degree) {
    const X=t.map(a=>Array.from({length:degree+1},(_,j)=>Math.pow((a-t.at(-1))/h,j)));
    const n=degree+1;
    const A=Array.from({length:n},(_,i)=>Array.from({length:n+1},(_,j)=>X.reduce((s,x,k)=>s+x[i]*(j===n?y[k]:x[j]),0)));
    for(let i=0;i<n;i++){let pivot=A[i][i];ck(Math.abs(pivot)>1e-10,"rank");A[i]=A[i].map(x=>x/pivot);for(let k=0;k<n;k++){if(k===i)continue;let b=A[k][i];A[k]=A[k].map((x,j)=>x-b*A[i][j]);}}
    return A.reduce((s,r)=>s+r[n],0);
  }
  ck(data.rows.length===10 && new Set(data.rows.map(([n,r])=>`${n}/${r}`)).size===10,"unique");
  for(const row of data.rows)ck(row[3].length===13 && row[3].every(x=>Number.isInteger(x)&&x>=0&&x<=data.n),"counts");
  const results={};
  for(const h of [50,25]){
    const rows=[];
    for(const [donor,reward,source,count] of data.rows){
      const y=count.map(v=>v/data.n);let last=-1;
      for(let i=4;i<y.length-h/25;i++){
        const times=data.steps.slice(i-4,i+1),ys=y.slice(i-4,i+1),t=times.at(-1),dest=t+h;
        ck(times.every(x=>x<=t)&&dest===data.steps[i+h/25],"causal");
        const drift=(ys[4]-ys[0])*h/(times[4]-times[0]);
        const preds={persistence:ys[4],mean3:mean(ys.slice(-3)),mean5:mean(ys),linear:poly(times,ys,h,1),quadratic:poly(times,ys,h,2),endpoint_drift:ys[4]+drift,half_drift:ys[4]+drift/2};
        for(const k in preds)preds[k]=clip(preds[k]);
        const disjoint=times[0]>last;if(disjoint)last=dest;
        rows.push({run:`${donor}/${reward}`,donor,reward,source,t,dest,history:times,disjoint,y:y[i+h/25],preds});
      }
    }
    const names=Object.keys(rows[0].preds);
    function metrics(rr){
      const runs=[...new Set(rr.map(r=>r.run))], weights=rr.map(r=>1/runs.length/rr.filter(q=>q.run===r.run).length);
      return Object.fromEntries(names.map(k=>{
        let loss=0,mse=0,bias=0,bins=Array(10).fill(0);
        rr.forEach((r,i)=>{const p=r.preds[k],w=weights[i],e=p-r.y;loss+=w*ll(r.y,p);mse+=w*e*e;bias+=w*e;bins[Math.min(9,Math.floor(10*p))]+=w*e;});
        return [k,{log_loss:loss,squared_error:mse,bias,ece:bins.reduce((s,x)=>s+Math.abs(x),0)}];
      }));
    }
    const m=metrics(rows), disjoint=rows.filter(r=>r.disjoint);
    let grouped={},sensitivity={};
    for(const field of ["donor","reward","run"]){
      const keys=[...new Set(rows.map(r=>r[field]))];grouped[field]=Object.fromEntries(keys.map(k=>[k,metrics(rows.filter(r=>r[field]===k))]));
      const exclusions=keys.map(k=>metrics(rows.filter(r=>r[field]!==k)));
      sensitivity[field]=Object.fromEntries(names.map(n=>{const a=exclusions.map(x=>x.persistence.log_loss-x[n].log_loss);return [n,[Math.min(...a),Math.max(...a)]];}));
    }
    results[h]={n:rows.length,disjoint_n:disjoint.length,metrics:m,disjoint_metrics:metrics(disjoint),grouped,sensitivity,rows};
  }
  const initial=data.rows.map(r=>r[3][0]/data.n), delta=data.rows.map(r=>(r[3][1]-r[3][0])/data.n);
  let eligible=0,crossings=0,sustained=0;for(const row of data.rows){const p=row[3].map(x=>x/data.n);
    for(let i=4;i+2<p.length;i++){if(p.slice(i-4,i+1).every(x=>x<=.1)){eligible++;if(p[i+1]>=.5&&p[i+2]>=.5)crossings++;}}
    if(p.some((x,i)=>i>0&&x>=.5&&p[i-1]>=.5))sustained++;
  }
  return {results,initial:{min:Math.min(...initial),max:Math.max(...initial),mean:mean(initial),sd:Math.sqrt(initial.reduce((s,x)=>s+(x-mean(initial))**2,0)/(initial.length-1)),change_step25:delta},event:{eligible,crossings,sustained},total_observations:data.rows.length*data.steps.length};
}
console.log(JSON.stringify(audit(data),null,2));
