// Node.js 18+; no external dependencies.
const fs=require("node:fs"),path=require("node:path");
function analyze(scores,metadata){
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  const key=r=>[r.c,r.a,r.m].join("|");
  const md=new Map(metadata.map(r=>[key(r),r]));
  if(scores.length!==48||md.size!==48)throw Error("expected 48 unique endpoints");
  const tasks=Object.keys(scores[0].scores).sort(), families=["agi_eval","bigbench","other"];
  const family=t=>t.startsWith("agi_eval_")?"agi_eval":t.startsWith("bigbench_")?"bigbench":"other";
  const rows=scores.map(r=>{const m=md.get(key(r));if(!m||![m.params,m.nonembed,m.tokens].every(v=>Number.isFinite(v)&&v>0))throw Error("missing metadata "+key(r));if(JSON.stringify(Object.keys(r.scores).sort())!==JSON.stringify(tasks)||tasks.some(t=>!Number.isFinite(r.scores[t])||r.scores[t]<0||r.scores[t]>1))throw Error("invalid scores");return {...r,...m,evalSha:r.sha,evalPath:r.path,mean:mean(tasks.map(t=>r.scores[t]))};});
  const corpora=[...new Set(rows.map(r=>r.c))].sort();
  const pairs=[];
  for(const s of rows)for(const l of rows)if(s.c===l.c&&s.params<l.params){
    const diff=tasks.map(t=>s.scores[t]-l.scores[t]), wins=diff.filter(d=>d>0).length,ties=diff.filter(d=>d===0).length;
    pairs.push({corpus:s.c,small:key(s),large:key(l),smallParams:s.params,largeParams:l.params,smallTokens:s.tokens,largeTokens:l.tokens,paramRatio:s.params/l.params,computeRatio:(s.params*s.tokens)/(l.params*l.tokens),nonembedComputeRatio:(s.nonembed*s.tokens)/(l.nonembed*l.tokens),smallMean:s.mean,largeMean:l.mean,gain:mean(diff),wins,ties,losses:tasks.length-wins-ties,strictAll:wins===tasks.length,weakAll:wins>0&&wins+ties===tasks.length,byFamily:Object.fromEntries(families.map(f=>[f,mean(diff.filter((_,i)=>family(tasks[i])===f))])),diff});
  }
  const summarize=p=>({pairs:p.length,wins:p.filter(x=>x.gain>0).length,ties:p.filter(x=>x.gain===0).length,losses:p.filter(x=>x.gain<0).length,strictAll:p.filter(x=>x.strictAll).length,weakAll:p.filter(x=>x.weakAll).length,meanGain:p.length?mean(p.map(x=>x.gain)):null,maxGain:p.length?Math.max(...p.map(x=>x.gain)):null});
  const budgets=[];
  for(const proxy of ["computeRatio","nonembedComputeRatio"])for(const cap of [1,1.05,1.15])for(const floor of [0,.8]){
    const q=pairs.filter(p=>p[proxy]>=floor&&p[proxy]<=cap);
    budgets.push({proxy,cap,floor,...summarize(q),byCorpus:Object.fromEntries(corpora.map(c=>[c,summarize(q.filter(p=>p.corpus===c))]))});
  }
  function select(pairs,t,corpus,proxy='computeRatio'){
    const eligible=pairs.filter(p=>p.corpus===corpus&&p[proxy]>=.8&&p[proxy]<=1.05);
    const devIdx=tasks.map((x,i)=>family(x)!==t?i:-1).filter(i=>i>=0);
    if(!eligible.length)return {corpus,held:t,candidates:0};
    const scored=eligible.map(p=>({p,dev:mean(devIdx.map(i=>p.diff[i]))})).sort((a,b)=>b.dev-a.dev||a.p.small.localeCompare(b.p.small)||a.p.large.localeCompare(b.p.large));
    const {p,dev}=scored[0];return {corpus,held:t,candidates:eligible.length,small:p.small,large:p.large,computeRatio:p.computeRatio,paramRatio:p.paramRatio,devGain:dev,testGain:p.byFamily[t]};
  }
  const held=corpora.flatMap(c=>families.map(t=>select(pairs,t,c)));
  // Post-hoc sensitivity after the predeclared total-parameter near-match set was empty.
  const heldNonembed=corpora.flatMap(c=>families.map(t=>select(pairs,t,c,'nonembedComputeRatio')));
  const audit=heldNonembed.map(h=>{const mutated=pairs.map(p=>({...p,diff:p.diff.map((v,i)=>family(tasks[i])===h.held?42:v),byFamily:{...p.byFamily,[h.held]:42}}));const q=select(mutated,h.held,h.corpus,'nonembedComputeRatio');return {corpus:h.corpus,held:h.held,candidates:h.candidates,unchanged:q.small===h.small&&q.large===h.large&&q.devGain===h.devGain};});
  if(audit.some(a=>!a.unchanged))throw Error('held-family mutation failure');
  const strict=pairs.filter(p=>p.computeRatio<=1),near=pairs.filter(p=>p.computeRatio>=.8&&p.computeRatio<=1.05);
  const sensitivity=Object.fromEntries(corpora.map(c=>[c,{strict:summarize(strict.filter(p=>p.corpus!==c)),near:summarize(near.filter(p=>p.corpus!==c))}]));
  const rowSummary=rows.map(({c,a,m,params,nonembed,tokens,mean,sha,evalSha,seed})=>({c,a,m,params,nonembed,tokens,mean,sha,evalSha,seed}));
  return {tasks,families:Object.fromEntries(families.map(f=>[f,tasks.filter(t=>family(t)===f).length])),rows:rowSummary,pairs,budgets,held,heldNonembed,audit,sensitivity};
}
function render(r){
 const esc=x=>String(x).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
 const cols={"c4_original":"#0072B2","redpajama":"#D55E00","refinedweb":"#009E73"};
 const corp=[...new Set(r.rows.map(p=>p.c))].sort(),colors=["#0072B2","#D55E00","#009E73"],col=c=>colors[corp.indexOf(c)];
 const w=1100,h=570, parts=[`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" font-family="Arial, sans-serif" font-size="13"><rect width="${w}" height="${h}" fill="white"/><text x="30" y="32" font-size="23" font-weight="bold">Architecture budget frontier — measured downstream scores</text>`];
 const line=(x,y,x2,y2,stroke="#b4b4b4",dash="")=>parts.push(`<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${stroke}" ${dash?`stroke-dasharray="${dash}"`:""}/>`);
 const txt=(x,y,s,extra="")=>parts.push(`<text x="${x}" y="${y}" ${extra}>${esc(s)}</text>`);
 const p1={x:80,y:95,w:440,h:375},p2={x:650,y:95,w:405,h:375};
 const vals=r.pairs.filter(p=>p.computeRatio<=1.15);
 const ylo=Math.min(-.02,...vals.map(p=>p.gain)),yhi=Math.max(.02,...vals.map(p=>p.gain));
 const minLog=Math.floor(Math.log10(Math.min(...vals.map(p=>p.computeRatio))));
 const X=v=>p1.x+(Math.log10(v)-minLog)/(Math.log10(1.15)-minLog)*p1.w,Y=v=>p1.y+(yhi-v)/(yhi-ylo)*p1.h;
 txt(p1.x,75,"A  All eligible smaller–larger pairs","font-weight='bold' font-size='16'");
 for(const v of Array.from({length:1-minLog},(_,i)=>10**(minLog+i))){line(X(v),p1.y,X(v),p1.y+p1.h);txt(X(v),p1.y+p1.h+20,v,"text-anchor='middle'");}
 for(let i=0;i<=5;i++){const v=ylo+(yhi-ylo)*i/5;line(p1.x,Y(v),p1.x+p1.w,Y(v));txt(p1.x-9,Y(v)+4,(100*v).toFixed(1),"text-anchor='end'");}
 line(p1.x,Y(0),p1.x+p1.w,Y(0),"#222","5 4");line(X(1),p1.y,X(1),p1.y+p1.h,"#222","5 4");
 for(const p of vals)parts.push(`<circle cx="${X(p.computeRatio)}" cy="${Y(p.gain)}" r="3.4" fill="${col(p.corpus)}" opacity=".65"/>`);
 txt(p1.x+p1.w/2,520,"Smaller / larger estimated training compute (log scale)","text-anchor='middle'");txt(20,282,"Mean task gain (percentage points)","transform='rotate(-90 20 282)' text-anchor='middle'");
 txt(p2.x,75,"B  Exploratory nonembedding-proxy selection","font-weight='bold' font-size='16'");
 const chosen=r.heldNonembed.filter(v=>v.candidates>0),max=Math.max(.001,...chosen.flatMap(v=>[Math.abs(v.devGain),Math.abs(v.testGain)]))*1.1;
 const YY=v=>p2.y+p2.h/2-v/max*p2.h/2;line(p2.x,YY(0),p2.x+p2.w,YY(0),"#222");
 for(const v of [-max,-max/2,0,max/2,max]){line(p2.x,YY(v),p2.x+p2.w,YY(v));txt(p2.x-8,YY(v)+4,(v*100).toFixed(2),"text-anchor='end'");}
 chosen.forEach((p,i)=>{const x=p2.x+(i+.5)*p2.w/chosen.length;for(const [j,v] of [p.devGain,p.testGain].entries())parts.push(`<rect x="${x-13+j*14}" y="${Math.min(YY(0),YY(v))}" width="12" height="${Math.abs(YY(v)-YY(0))}" fill="${j?"#0072B2":"#999"}"/>`);txt(x,490,`${corp.indexOf(p.corpus)+1}:${p.held==="agi_eval"?"A":p.held==="bigbench"?"B":"O"}`,"text-anchor='middle' font-size='11'");});
 txt(p2.x,518,"Grey: development  •  Blue: held-out");txt(p2.x,540,"Primary total-parameter near-match set: empty");
 corp.forEach((c,i)=>{parts.push(`<circle cx="${80+i*156}" cy="547" r="5" fill="${col(c)}"/>`);txt(90+i*156,551,`${i+1}: ${c}`,"font-size='11'");});
 parts.push("</svg>");return parts.join("\n")+"\n";
}
module.exports={analyze,render};
if(require.main===module){const src=path.join(__dirname,"../2026-12-06-endpoint-transfer");const read=p=>JSON.parse(fs.readFileSync(p,"utf8"));const cs=["c4","rpj","rw"];const scores=cs.flatMap(c=>["a","b"].flatMap(s=>read(path.join(src,"input-"+c+"-"+s+".json"))));const metadata=cs.flatMap(c=>read(path.join(__dirname,"metadata-"+c+".json")));const result=analyze(scores,metadata);fs.writeFileSync(path.join(__dirname,"results.json"),JSON.stringify(result,null,2)+"\n");fs.writeFileSync(path.join(__dirname,"summary.svg"),render(result));}
