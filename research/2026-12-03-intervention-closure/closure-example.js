function rank(A){A=A.map(r=>r.slice());let k=0;for(let j=0;j<A[0].length;j++){let p=A.findIndex((r,i)=>i>=k&&Math.abs(r[j])>1e-12);if(p<0)continue;[A[k],A[p]]=[A[p],A[k]];let q=A[k][j];A[k]=A[k].map(v=>v/q);for(let i=0;i<A.length;i++)if(i!==k){let q=A[i][j];A[i]=A[i].map((v,h)=>v-q*A[k][h])}k++}return k}
function rowmul(r,J){return J[0].map((_,j)=>r.reduce((s,v,i)=>s+v*J[i][j],0))}
function closure(C,Js){let rows=C.slice(),ranks=[rank(rows)];for(let k=0;k<Js[0].length;k++){let old=rank(rows);let next=rows.concat(rows.flatMap(r=>Js.map(J=>rowmul(r,J))));let n=rank(next);ranks.push(n);rows=next;if(n===old)break}return ranks}
const J1=[[0,1,0],[0,-1,0],[0,0,-2]],J2=[[0,0,0],[0,-1,1],[0,0,-2]],C=[[1,0,0]];
const result={label:"synthetic linear family, not LLM data",J1,J2,C,J1_only:closure(C,[J1]),J2_only:closure(C,[J2]),shared:closure(C,[J1,J2])};if(JSON.stringify(result.shared)!=="[1,2,3,3]")throw Error("unexpected closure");console.log(JSON.stringify(result,null,2));
