import json
import numpy as np
from scipy.optimize import linprog
counts={'inverted': [[0,67,272],[25,129,429],[50,143,447],[75,145,444],[100,136,465],[125,148,461],[150,141,464],[175,151,459],[200,148,473],[225,143,474],[250,146,472],[275,148,477],[300,149,475]], 'wronglabel': [[0,71,267],[25,74,272],[50,69,283],[75,83,300],[100,88,302],[125,71,309],[150,86,321],[175,93,315],[200,93,319],[225,99,334],[250,91,322],[275,98,347],[300,97,337]]}
rows=[]; constants=[]
for arm, vals in counts.items():
    a=np.array(vals)/[1,500,500]
    for i in range(4,len(a)):
        w=a[i-4:i+1]; x=(w[:,0]-w[-1,0])/25; l=w[:,1]; u=l+1-w[:,2]
        constants.append(float(u.min()-l.max()))
        X=np.array([x**0,x,x**2]).T; A=X.T
        for order,t in [(1,[0,1,0]),(2,[0,0,2])]:
            t=np.array(t); ols=np.linalg.pinv(X).T@t
            for M in [0,.005,.02,.1]:
                d=u-l+M/3*abs(x)**3
                sol=linprog(np.r_[d,d],A_eq=np.c_[A,-A],b_eq=t,bounds=(0,None),method='highs'); assert sol.success
                rows.append({'arm':arm,'order':order,'M':M,'origin':int(w[-1,0]),'width':float(sol.fun),'ols_width':float(abs(ols)@d)})
summary=[]
for order in [1,2]:
    for M in [0,.005,.02,.1]:
        r=[v for v in rows if v['order']==order and v['M']==M]
        summary.append({'order':order,'M':M,'width':sum(v['width'] for v in r),'ols_width':sum(v['ols_width'] for v in r)})
print(json.dumps({'rows':rows,'summary':summary,'constant_curve_feasible':sum(c>=0 for c in constants),'constant_curve_strictly_feasible':sum(c>0 for c in constants),'minimum_constant_interval_width':min(constants)},indent=2))
