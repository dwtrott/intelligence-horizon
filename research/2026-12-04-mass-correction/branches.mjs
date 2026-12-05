// node branches.mjs > branches.json
function branches(){
 const kc=Math.cbrt(.48), mass0=2.35, slope=3*kc**2/.8/mass0, a=kc/.8,b=-(4/3)*a**3/.8,c=kc*a,d=kc*b-(4/3)*c**3, cubic=(kc*d-4/3)/mass0, amp=Math.sqrt(-slope/cubic);
 function bisect(f,l,h){if(f(l)>0||f(h)<0)throw Error("invalid bracket");for(let i=0;i<100;i++){const m=(l+h)/2;if(f(m)>0)h=m;else l=m;}return(l+h)/2;}
 const hidden=(x,k)=>{const y=bisect(y=>Math.atanh(2*y)/2-.2*y-k*x,0,.499999999999);return [y,.5*Math.tanh(2*k*y)];};
 const vector=(x,y,z,k)=>[.5*Math.tanh(2*(.4*x+k*z))-x,.5*Math.tanh(2*(.2*y+k*x))-y,.5*Math.tanh(2*k*y)-z];
 const rows=[];for(let j=2;j<=6;j++){const delta=10**-j,k=kc+delta,x=bisect(x=>{const [y,z]=hidden(x,k);return (Math.atanh(2*x)/2-.4*x-k*z)/x;},1e-8,.4999999999),[y,z]=hidden(x,k),q=[x,y,z].map(v=>1-4*v*v),D=[1-.4*q[0],1-.2*q[1],1],g=q.map(v=>v*k),product=g.reduce((a,b)=>a*b,1),lambda=bisect(s=>D.reduce((a,b)=>a*(s+b),1)-product,-Math.min(...D),2),S=-D[0]+product/(D[1]*D[2]),M=1+product*(D[1]+D[2])/(D[1]*D[2])**2;rows.push({delta,k,x,y,z,amplitudeRatio:x/(amp*Math.sqrt(delta)),residual:Math.max(...vector(x,y,z,k).map(Math.abs)),lambda,static:S,mass:M,corrected:S/M,criticalRateRatio:lambda/(-2*slope*delta)});}
 return {amp,slope,cubic,rows};
}
console.log(JSON.stringify(branches(),null,2));
