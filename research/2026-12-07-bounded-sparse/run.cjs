function run(sparse,dense){
 const ij=[[0,0],[1,0],[0,1],[2,0],[1,1],[0,2],[3,0],[2,1],[1,2],[0,3]],add=(a,b)=>[a[0]+b[0],a[1]+b[1]],mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]],conj=a=>[a[0],-a[1]],abs=a=>Math.hypot(...a),sc=(a,s)=>[a[0]*s,a[1]*s],sub=(a,b)=>add(a,sc(b,-1));
 const plus=(p,q)=>{const r=new Map(p);for(const [k,v] of q)r.set(k,add(r.get(k)||[0,0],v));return r},scale=(p,a)=>new Map([...p].map(([k,v])=>[k,mul(v,a)])),mon=(j,k,c)=>new Map([[10*j+k,c]]),prod=(p,q)=>{const r=new Map;for(const [i,a] of p)for(const [j,b] of q){const k=i+j;if(Math.floor(i/10)+Math.floor(j/10)+i%10+j%10>9)throw Error("degree >9");r.set(k,add(r.get(k)||[0,0],mul(a,b)));}return r},pow=(p,n)=>{let r=mon(0,0,[1,0]);while(n--)r=prod(r,p);return r},pc=p=>new Map([...p].map(([k,c])=>[10*(k%10)+Math.floor(k/10),conj(c)])),compose=(p,z,w)=>{let r=new Map;for(const [k,c] of p)if(abs(c)>0)r=plus(r,scale(prod(pow(z,Math.floor(k/10)),pow(w,k%10)),c));return r},poly=a=>new Map(a.map((c,i)=>[10*ij[i][0]+ij[i][1],c])),deg=k=>Math.floor(k/10)+k%10;
 const z=mon(1,0,[1,0]),w=pc(z),u=scale(plus(z,w),[.5,0]),v=scale(plus(z,scale(w,[-1,0])),[0,-.5]),major=(p,R)=>[...p].reduce((s,[k,c])=>s+abs(c)*R**deg(k),0),lip=(p,R)=>[...p].reduce((s,[k,c])=>s+(deg(k)?deg(k)*abs(c)*R**(deg(k)-1):0),0);
 function evalH(n,z){let w=conj(z),z2=mul(z,z),w2=conj(z2),zw=mul(z,w),m=[ [1,0],z,w,z2,zw,w2,mul(z2,z),mul(z2,w),mul(z,w2),mul(w2,w) ];return n.H.reduce((r,c,i)=>add(r,mul(c,m[i])),[0,0]);}
 function evalF(C,z){const [x,y]=z,xx=x*x,yy=y*y,xy=x*y,m=[1,x,y,xx,xy,yy,xx*x,xx*y,x*yy,yy*y];return C.map(c=>c.reduce((a,b,i)=>a+b*m[i],0));}
 function step(n,z,R){const s=z[0]*z[0]+z[1]*z[1];if(s>R*R)z=sc(z,R/Math.sqrt(s));const r2=z[0]*z[0]+z[1]*z[1];return mul(add(n.lam,sc(n.g,r2)),z);}
 const out={sourceSparse:"c663856c288d194c91aa613ef43399ba9d1e1c11",sourceDense:"49a4badb2cb15a47bc923cd7b1a7a6108308c3c2",families:[],stressCount:0,stressViolations:0,trajectoryCount:0,validChecks:0,violations:0};
 for(const [name,m] of Object.entries(sparse.models)){
  const dm=dense.models[name];
  for(const row of [{offset:0,n:m.critical},...m.families]){
   const n=row.n,C=row.offset===0?dm.critical.corrected:dm.families.find(f=>f.offset===row.offset).corrected;
   const F=compose(poly(C[0].map((c,i)=>[c,C[1][i]])),u,v),H=poly(n.H),G=plus(mon(1,0,n.lam),mon(2,1,n.g)),res=plus(compose(F,H,pc(H)),scale(compose(H,G,pc(G)),[-1,0]));
   const L=abs(n.lam)**2,d=mul(conj(n.lam),n.g)[0],A=abs(n.g)**2,record={name,offset:row.offset,L,d,A,radii:[],stressMax:0};
   for(const R of [.01,.025,.05]){
    const S=R*R,ratio=L+2*d*S+A*S*S,derivativeLower=L+Math.min(0,4*d*S),invariant=ratio<=1&&derivativeLower>0;
    const r={R,ratio,derivativeLower,invariant};record.radii.push(r);if(!invariant)continue;
    const eps=major(res,R),decodedRadius=major(H,R),margin=.01,K=lip(F,decodedRadius+margin),bounds=[0],actual=Array(201).fill(0);
    for(let i=1;i<=200;i++)bounds[i]=eps+K*bounds[i-1];
    const firstInvalid=bounds.findIndex(b=>b>margin);
    for(const f of [.25,.5,1])for(let p=0;p<32;p++){
      let x=[R*f*Math.cos(p*Math.PI/16),R*f*Math.sin(p*Math.PI/16)],y=evalH(n,x);out.trajectoryCount++;
      for(let i=1;i<=200;i++){x=step(n,x,R);y=evalF(C,y);let e=abs(sub(y,evalH(n,x)));if(!Number.isFinite(e))e=Infinity;actual[i]=Math.max(actual[i],e);if(firstInvalid<0||i<firstInvalid){out.validChecks++;if(e>bounds[i]+1e-12)out.violations++;}}
    }
    Object.assign(r,{eps,decodedRadius,K,firstInvalid:firstInvalid<0?null:firstInvalid,horizons:[1,10,50,100,200].map(h=>({h,bound:bounds[h],valid:firstInvalid<0||h<firstInvalid,observed:Number.isFinite(actual[h])?actual[h]:null})),maxObserved:Number.isFinite(Math.max(...actual))?Math.max(...actual):null,residualByDegree:Array.from({length:10},(_,j)=>[...res].filter(([k])=>deg(k)===j).reduce((s,[k,c])=>s+abs(c),0))});
   }
   for(const R0 of [.05,.1,1,10,100])for(let p=0;p<32;p++){
    const x=[R0*Math.cos(p*Math.PI/16),R0*Math.sin(p*Math.PI/16)],y=step(n,x,.05),a=abs(y);out.stressCount++;record.stressMax=Math.max(record.stressMax,a);if(a>.05+1e-12)out.stressViolations++;
   }
   out.families.push(record);
  }
 }
 return out;
}
function plot(o){
 let s='<svg xmlns="http://www.w3.org/2000/svg" width="900" height="460" viewBox="0 0 900 460"><rect width="900" height="460" fill="white"/><g font-family="sans-serif" fill="#222"><text x="30" y="28" font-size="19" font-weight="bold">Bounded sparse dynamics: finite-horizon error budget</text><text x="30" y="50" font-size="12">Teacher critical map; coefficient majorant vs maximum sampled error; invalid bounds omitted</text>';
 const r=o.families.find(f=>f.name==="teacher"&&f.offset===0).radii.filter(x=>x.invariant);
 const X=h=>80+760*Math.log10(h)/Math.log10(200),Y=v=>380-(Math.log10(Math.max(v,1e-15))+15)*22;
 for(let n=-15;n<=-1;n+=2)s+=`<line x1="80" x2="840" y1="${Y(10**n)}" y2="${Y(10**n)}" stroke="#ddd"/><text x="72" y="${Y(10**n)+4}" text-anchor="end" font-size="11">10^${n}</text>`;
 for(const h of [1,10,50,100,200])s+=`<text x="${X(h)}" y="400" font-size="11" text-anchor="middle">${h}</text>`;
 const cols=["#0072b2","#009e73","#d55e00"];r.forEach((a,i)=>{for(const k of ["bound","observed"]){const hs=a.horizons.filter(h=>h.valid&&h[k]!=null);s+=`<path d="${hs.map((h,j)=>`${j?"L":"M"}${X(h.h)} ${Y(h[k])}`).join(" ")}" fill="none" stroke="${cols[i]}" stroke-width="2" ${k==="observed"?'stroke-dasharray="4 3"':''}/>`;hs.forEach(h=>s+=`<circle cx="${X(h.h)}" cy="${Y(h[k])}" r="3" fill="${cols[i]}"/>`);}s+=`<text x="${80+i*140}" y="430" fill="${cols[i]}" font-size="12">R=${a.R}</text>`;});
 return s+'<text x="525" y="430" font-size="12">Solid: bound; dashed: sampled error</text></g></svg>\n';
}
if(require.main===module){const fs=require('fs'),p=require('path');const read=(x)=>JSON.parse(fs.readFileSync(p.join(__dirname,x),'utf8'));const o=run(read('../2026-12-07-sparse-normal-form/results.json'),read('../2026-12-07-compiled-center/results.json'));fs.writeFileSync(p.join(__dirname,'results.json'),JSON.stringify(o,null,2)+'\n');fs.writeFileSync(p.join(__dirname,'summary.svg'),plot(o));}
module.exports={run,plot};
