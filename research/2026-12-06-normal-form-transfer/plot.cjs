"use strict";
const fs=require("node:fs");
function plot(r){
 const W=1200,H=860;let s='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,Helvetica,sans-serif" fill="#182631">';
 const txt=(x,y,t,size=15,opts="")=>'<text x="'+x+'" y="'+y+'" font-size="'+size+'" '+opts+'>'+t+'</text>';
 const line=(x,y,u,v,c="#c9d2da",w=1,opts="")=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" '+opts+'/>';
 const path=(p,c,w=2,opts="")=>'<path d="'+p.map(([x,y],i)=>(i?"L":"M")+x.toFixed(2)+" "+y.toFixed(2)).join(" ")+'" fill="none" stroke="'+c+'" stroke-width="'+w+'" '+opts+'/>';
 const blue="#0072B2",orange="#D55E00",grey="#8896a4",green="#009E73";
 s+=txt(34,37,"Normal-form fidelity and held-seed transfer",27,'font-weight="bold"')+txt(34,61,"Intelligence Horizon · 2026-12-06 · measured derived score vs analytical toy system",15);
 // panel A: held-seed observed score at target, not a training map phase label
 let x0=68,y0=122,w=490,h=263;
 let sx=t=>x0+Math.log10(1+t)/Math.log10(143001)*w, sy=v=>y0+(1-v)/2*h;
 s+=txt(x0,104,"A  Published score trajectories (tanh transformed)",17,'font-weight="bold"');
 for(let v=-1;v<=1;v+=.5){s+=line(x0,sy(v),x0+w,sy(v));s+=txt(x0-9,sy(v)+5,String(v),12,'text-anchor="end"');}
 for(const t of [10,100,1000,10000,100000]){s+=line(sx(t),y0,sx(t),y0+h);s+=txt(sx(t),y0+h+18,t>=1000?t/1000+"k":t,12,'text-anchor="middle"');}
 for(const seed of r.seeds){const rows=r.rows.filter(q=>q.seed===seed&&q.method==="reference");s+=path(rows.map(q=>[sx(q.target),sy(q.y)]),seed===3||seed===4?orange:grey,seed===3||seed===4?2.4:1.5);}
 s+=txt(x0+w/2,y0+h+40,"Training step (log scale)",13,'text-anchor="middle"')+txt(x0+7,y0+17,"Orange: seeds 3, 4 (descriptive, not model inputs)",12);
 // panel B
 x0=670;y0=122;w=480;h=263;
 s+=txt(x0,104,"B  Held-out prediction error (230 targets)",17,'font-weight="bold"');
 const ms=[["Persistence","persistence"],["History","historical"],["Reference","reference"],["Ref. deviation","reference_deviation"],["Additive","additive"],["Nonlinear","nonlinear"]];
 const lo=-2.1,hi=0;
 const bx=v=>x0+(Math.log10(v)-lo)/(hi-lo)*w;
 for(const v of [.01,.03,.1,.3,1]){s+=line(bx(v),y0,bx(v),y0+h);s+=txt(bx(v),y0+h+18,String(v),12,'text-anchor="middle"');}
 ms.forEach(([n,k],i)=>{const yy=y0+11+i*41, v=r.aggregate[k].mse;s+=txt(x0-8,yy+17,n,12,'text-anchor="end"')+'<rect x="'+x0+'" y="'+yy+'" width="'+(bx(v)-x0)+'" height="24" fill="'+(k==="additive"?blue:k==="nonlinear"?orange:grey)+'"/>'+txt(bx(v)+5,yy+17,v.toFixed(4),12);});
 s+=txt(x0+w/2,y0+h+40,"MSE (log scale; lower is better)",13,'text-anchor="middle"');
 // panel C
 x0=68;y0=485;w=490;h=286;
 const cx=b=>x0+(b-.2)/1.8*w, cy=v=>y0+(3.2-v)/3.9*h;
 s+=txt(x0,467,"C  Identical spectrum, different cubic coefficient",17,'font-weight="bold"');
 for(const v of [-.5,0,1,2,3]){s+=line(x0,cy(v),x0+w,cy(v),v===0?"#253746":"#c9d2da",v===0?1.5:1);s+=txt(x0-9,cy(v)+5,String(v),12,'text-anchor="end"');}
 for(const b of [.2,.5,1,1.5,2]){s+=line(cx(b),y0,cx(b),y0+h);s+=txt(cx(b),y0+h+18,b,12,'text-anchor="middle"');}
 s+=path(r.theory.map(q=>[cx(q.b),cy(q.cubic)]),blue,3);
 s+=line(cx(Math.sqrt(.625)),y0,cx(Math.sqrt(.625)),y0+h,orange,1.5,'stroke-dasharray="5 4"');
 s+=txt(x0+8,y0+18,"All: critical μ = 1.2, hidden multiplier = 0.7",12);
 s+=txt(x0+w/2,y0+h+40,"Hidden input coefficient b",13,'text-anchor="middle"');
 // panel D
 x0=670;y0=485;w=480;h=286;
 const min= Math.min(...r.branches.map(q=>q.mu),1.2)-.02,max=Math.max(...r.branches.map(q=>q.mu),1.2)+.02;
 const dx=v=>x0+(v-min)/(max-min)*w,dy=v=>y0+h-v/.72*h;
 s+=txt(x0,467,"D  Nonzero fixed-point branches (positive x)",17,'font-weight="bold"');
 for(let i=0;i<=4;i++){let v=min+(max-min)*i/4;s+=line(dx(v),y0,dx(v),y0+h)+txt(dx(v),y0+h+18,v.toFixed(2),12,'text-anchor="middle"');}
 for(const v of [0,.2,.4,.6]){s+=line(x0,dy(v),x0+w,dy(v))+txt(x0-8,dy(v)+5,String(v),12,'text-anchor="end"');}
 s+=line(dx(1.2),y0,dx(1.2),y0+h,grey,1.5,'stroke-dasharray="5 4"');
 for(const [b,c] of [[.5,blue],[1,orange],[2,green]]){s+=path([[dx(1.2),dy(0)],...r.branches.filter(q=>q.b===b).map(q=>[dx(q.mu),dy(q.x)])],c,2.8);}
 s+=txt(x0+10,y0+18,"b = 0.5 (blue); 1 (orange); 2 (green)",12);
 s+=txt(x0+w/2,y0+h+40,"Parameter μ (branch stability not plotted)",13,'text-anchor="middle"');
 s+=txt(34,842,"A–B: retrospective published aggregate; C–D: constructed bounded map, not LLM phase transitions.",13)+"</g></svg>\n";
 return s;
}
if(require.main===module)fs.writeFileSync(process.argv[3]||"summary.svg",plot(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))));
module.exports={plot};
