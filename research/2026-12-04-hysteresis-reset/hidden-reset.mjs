// Exploratory follow-up chosen after the main sweep. Same observed x, different hidden y.
const b=1/3+.05,k=.998701498;
function Y(t){let y=t;for(let i=0;i<80;i++)y=Math.tanh((y+t)/2);return y}
function step(x,y){return [Math.tanh(k*x+b*x*y),Math.tanh((y+x*x)/2)]}
function runReset(){let rows=[0,.36].map(y0=>{let x=.15,y=y0,trace=[{t:0,x,y}];for(let t=1;t<=50000;t++){[x,y]=step(x,y);if([1,2,3,4,5,10,100,1000,10000,50000].includes(t))trace.push({t,x,y})}return {y0,trace}});let barriers=[.16,.18].map(x=>{let y=Y(x*x);return {x,y,K:Math.atanh(x)/x-b*y,increment:step(x,y)[0]-x}});return {rows,barriers,halfGap:Math.abs(rows[0].trace.at(-1).x-rows[1].trace.at(-1).x)/2}}
export {runReset};
