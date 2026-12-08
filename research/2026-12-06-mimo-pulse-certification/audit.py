import json,itertools,sys
from pathlib import Path
import numpy as np
seed=61206
def rng():
 global seed
 seed=(seed*1664525+1013904223)%2**32
 return seed/2**32
def ortho(n):
 u=np.array([2*rng()-1 for _ in range(n)]);v=np.array([2*rng()-1 for _ in range(n)]);b=u/np.linalg.norm(u);w=v-b*(b@v);return np.stack([b,w/np.linalg.norm(w)],axis=1)
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'../2026-12-06-flip-oscillatory/inputs.json'
mods=[]
for m in json.loads(source.read_text())['weights']:
 A=np.array(m['W']);A*=.8/np.linalg.norm(A,'fro');B=ortho(len(A));C=ortho(len(A));mods.append((A,B,C))
reference=['0000000111??3????????????????55555555555555555555','00000000222??????44444444444444444444444444444444','000000?11?22?????????4444444444444444444444444444','0000001?222222??????????4444444444444444444444444','000000001??55555555555555555555555555555555555555','0000000111???555555555555555555555555555555555555','0000000111??5555555555555555555555555555555555555','000000?22?444444444444444444444444444444444444444','00000002??444444444444444444444444444444444444444','0000001122?3?444444444444444444444444444444444444']
matched=0;distance=1;all_counts=[]
for ((A,B,C),(D,P,Q)),ref in zip(itertools.combinations(mods,2),reference):
 counts=[]
 for k in np.arange(49)/4:
  J=np.block([[A,k*B@Q.T],[k*P@C.T,D]])
  ev=np.abs(np.linalg.eigvals(J));counts.append(int(np.sum(ev>1)));distance=min(distance,float(np.min(abs(ev-1))))
 assert len(ref)==49,(len(ref),ref)
 for x,y in zip(ref,counts):
  if x!='?':
   assert int(x)==y,(ref,counts);matched+=1
 all_counts.append(counts)
print(json.dumps(dict(matched=matched,all_targets=490,minimum_eigen_modulus_distance=distance,counts=all_counts)))
