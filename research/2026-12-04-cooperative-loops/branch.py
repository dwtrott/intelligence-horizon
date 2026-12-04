import json
import numpy as np
from scipy.optimize import root
D=np.diag([.6,.8,1.]);A=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
k=np.linalg.det(D)**(1/3);J=-D+k*A
_,_,V=np.linalg.svd(J);v=V[-1];v*=np.sign(v[0]);_,_,V=np.linalg.svd(J.T);w=V[-1];w/=w@v
assert min(v)>0 and min(w)>0
s=w@A@v;b=-4/3*(w@v**3);assert s>0>b
rows=[]
for d in [1e-6,1e-5,1e-4,.001,.01]:
    W=4*(-D+(k+d)*A+np.eye(3));f=lambda x:.5*np.tanh(W@x/2)-x
    sol=root(f,v*np.sqrt(-s/b*d),tol=1e-12);x=sol.x;Jx=np.diag(1/(4*np.cosh(W@x/2)**2))@W-np.eye(3)
    res=max(abs(f(x)));alpha=max(np.linalg.eigvals(Jx).real);assert res<1e-12 and min(x)>0 and alpha<0
    rows.append([d,float(w@x),float((w@x)/np.sqrt(-s/b*d)),float(alpha),float(res)])
print(json.dumps(dict(k=float(k),v=v.tolist(),w=w.tolist(),s=float(s),b=float(b),amplitude_squared_coefficient=float(-s/b),rows=rows),sort_keys=True,separators=(',',':')))
