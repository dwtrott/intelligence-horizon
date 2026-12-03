// Deterministic byte-level acquisition and aggregation; no score-based filtering.
function assert(ok,msg){if(!ok)throw Error(msg)}
function b64(s){
  const abc="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const clean=s.replace(/\s/g,"");assert(clean.length%4===0,"bad base64 length");
  const arr=new Uint8Array(clean.length/4*3-(clean.endsWith("==")?2:clean.endsWith("=")?1:0));
  let j=0;for(let i=0;i<clean.length;i+=4){let a=abc.indexOf(clean[i]),b=abc.indexOf(clean[i+1]),c=clean[i+2]==="="?0:abc.indexOf(clean[i+2]),d=clean[i+3]==="="?0:abc.indexOf(clean[i+3]);assert(Math.min(a,b,c,d)>=0,"bad base64");let n=(a<<18)|(b<<12)|(c<<6)|d;if(j<arr.length)arr[j++]=n>>16;if(j<arr.length)arr[j++]=n>>8;if(j<arr.length)arr[j++]=n;}
  return arr;
}
function sha1(bytes){
 const n=bytes.length, m=Math.ceil((n+9)/64)*64, p=new Uint8Array(m);p.set(bytes);p[n]=128;const dv=new DataView(p.buffer);dv.setUint32(m-8,Math.floor(n/0x20000000));dv.setUint32(m-4,(n*8)>>>0);
 let h=[0x67452301,0xefcdab89,0x98badcfe,0x10325476,0xc3d2e1f0];const w=new Int32Array(80),rot=(a,b)=>(a<<b)|(a>>>(32-b));
 for(let i=0;i<m;i+=64){for(let j=0;j<16;j++)w[j]=dv.getInt32(i+4*j);for(let j=16;j<80;j++)w[j]=rot(w[j-3]^w[j-8]^w[j-14]^w[j-16],1);
 let [a,b,c,d,e]=h;for(let j=0;j<80;j++){let f,k;if(j<20){f=(b&c)|(~b&d);k=0x5a827999}else if(j<40){f=b^c^d;k=0x6ed9eba1}else if(j<60){f=(b&c)|(b&d)|(c&d);k=0x8f1bbcdc}else{f=b^c^d;k=0xca62c1d6}let t=(rot(a,5)+f+e+k+w[j])|0;e=d;d=c;c=rot(b,30);b=a;a=t}
 h=h.map((x,j)=>(x+[a,b,c,d,e][j])|0)}
 return h.map(x=>(x>>>0).toString(16).padStart(8,"0")).join("");
}
function blobHash(bytes){let head=Array.from("blob "+bytes.length+"\0",x=>x.charCodeAt(0));let a=new Uint8Array(head.length+bytes.length);a.set(head);a.set(bytes,head.length);return sha1(a)}
function npy(bytes,descr,shape){
 assert(bytes[0]===147&&String.fromCharCode(...bytes.slice(1,6))==="NUMPY"&&bytes[6]===1&&bytes[7]===0,"NPY v1");
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),off=10+view.getUint16(8,true);
 const hdr=String.fromCharCode(...bytes.slice(10,off));
 const got=hdr.match(/'shape':\s*\(([^)]*)\)/);assert(got&&got[1].split(",").map(x=>x.trim()).filter(Boolean).map(Number).join(",")===shape.join(","),"shape: "+hdr);
 assert(hdr.includes("'descr': '"+descr+"'")&&hdr.includes("'fortran_order': False"),"dtype/order: "+hdr);
 const len=shape.reduce((a,b)=>a*b,1);assert(off+8*len===bytes.length,"npy length");
 const values=new Float64Array(len);for(let i=0;i<len;i++)values[i]=descr==="<i8"?Number(view.getBigInt64(off+8*i,true)):view.getFloat64(off+8*i,true);
 return values;
}
const filespec={"test_answer_types5_seed2.npy":["<i8",[5000,5]],"train_answer_types5_seed2.npy":["<i8",[7500,5]],"train_num_tokens.npy":["<i8",[7500]],"train_perplexities.npy":["<f8",[7500]]};
function counts(x){const c=[0,0,0];for(const z of x){assert(Number.isInteger(z)&&z>=0&&z<=2,"unknown label");c[z]++}
 return {counts:c,correct:c[0]/x.length,recognized:(c[0]+c[1])/x.length,conditional:c[0]+c[1]?c[0]/(c[0]+c[1]):null};}
function summarize(run,step,files,meta){
 const x={};const hashes={};for(const [name,[dtype,shape]] of Object.entries(filespec)){const bytes=files[name];const m=meta[name];assert(bytes.length===m.size,"size mismatch");const hash=blobHash(bytes);assert(hash===m.sha,"blob mismatch "+name);hashes[name]=hash;x[name]=npy(bytes,dtype,shape);}
 const tokens=x.train_num_tokens??x["train_num_tokens.npy"],ppl=x["train_perplexities.npy"];let wt=0,loss=0;for(let i=0;i<tokens.length;i++){assert(Number.isSafeInteger(tokens[i])&&tokens[i]>0&&Number.isFinite(ppl[i])&&ppl[i]>0,"nonpositive/nonfinite token or perplexity");wt+=tokens[i];loss+=tokens[i]*Math.log(ppl[i]);}
 return {run,step,hashes,train:counts(x["train_answer_types5_seed2.npy"]),test:counts(x["test_answer_types5_seed2.npy"]),train_token_weighted_nll:loss/wt,train_solution_tokens:wt};
}
