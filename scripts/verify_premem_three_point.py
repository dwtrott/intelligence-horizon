import json,sys,hashlib,math,itertools
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]); raw=p.read_bytes(); d=json.loads(raw)
assert hashlib.sha256(raw).hexdigest()=='ba93646b06a667c771c44861c5499ef8b4b34916f1eb974f205ee6f29f6c42eb'
assert len(d['panel'])==30 and len(d['train'])==9 and len(d['test'])==6
lookup={(r['run'],r['step']):r for r in d['panel']}; assert len(lookup)==30
assert set(d['train_runs']).isdisjoint(d['test_runs'])
for r in d['panel']:
    for part,n in [('train',37500),('test',25000)]:
        c=r[part]['counts']; assert sum(c)==n and min(c)>=0
        assert abs(r[part]['correct']-c[0]/n)<1e-15
        assert abs(r[part]['recognized']-(c[0]+c[1])/n)<1e-15
        assert abs(r[part]['conditional']-c[0]/(c[0]+c[1]))<1e-15

def derivatives(x,y):
    s1=(y[1]-y[0])/(x[1]-x[0]);s2=(y[2]-y[1])/(x[2]-x[1]);a=2*(s2-s1)/(x[2]-x[0]);return s2+a*(x[2]-x[1])/2,a
max_feature=0; gains={'train':[],'test':[]}
for split in ['train','test']:
    for r in d[split]:
        h=r['history_steps']; assert len(h)==3 and h[0]<h[1]<h[2]==r['origin']<r['destination']
        assert r['run'] in d[split+'_runs']
        q=[lookup[(r['run'],s)] for s in h]; x=np.array(h)/312
        y=[s['test']['correct'] for s in q];z=[s['train']['correct'] for s in q]
        v,a=derivatives(x,y);w,b=derivatives(x,z)
        feat=np.array([q[-1]['train_token_weighted_nll'],math.log(h[-1]),y[-1],sum(y)/3,v,a,z[-1],w,b]);max_feature=max(max_feature,np.max(abs(feat-r['x'])))
        assert abs(r['y']-lookup[(r['run'],r['destination'])]['test']['correct'])<1e-15
        mat=np.array([derivatives(x,np.eye(3)[j]) for j in range(3)]).T
        gains[split].append(np.sum(abs(mat),axis=1).tolist())
assert max_feature<1e-12
X=np.array([r['x'] for r in d['train']]);Y=np.array([r['y'] for r in d['train']]);T=np.array([r['x'] for r in d['test']]);y=np.array([r['y'] for r in d['test']]);
def logit(p): p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))
def sigmoid(x):return 1/(1+np.exp(-x))
max_pred=0;max_grad=0;max_coef=0;max_metric=0
preds={'persistence':T[:,2],'mean3':T[:,3]}
for model,k in [('history_loss_step',6),('static',7),('velocity',8),('acceleration',9)]:
    mu=X[:,:k].mean(0);sd=X[:,:k].std(0);sd[sd==0]=1
    A=np.column_stack((np.ones(len(X)),(X[:,:k]-mu)/sd));B=np.column_stack((np.ones(len(T)),(T[:,:k]-mu)/sd));D=np.diag([0]+[1]*k);off=logit(X[:,2]);b=np.zeros(k+1)
    for i in range(50):
        v=sigmoid(off+A@b);g=A.T@(v-Y)/len(Y)+D@b;H=(A.T*(v*(1-v)))@A/len(Y)+D
        if np.max(abs(g))<1e-13:break
        b-=np.linalg.solve(H,g)
    assert np.max(abs(g))<1e-11;max_grad=max(max_grad,np.max(abs(g)));max_coef=max(max_coef,np.max(abs(b-d['fits'][model]['coefficients'])))
    preds[model]=sigmoid(logit(T[:,2])+B@b)
for name,pred in preds.items():
    max_pred=max(max_pred,max(abs(pred[i]-r['predictions'][name]) for i,r in enumerate(d['test'])))
    loss=-y*np.log(pred)-(1-y)*np.log1p(-pred);e=pred-y
    for key,val in [('log_loss',loss.mean()),('mse',np.mean(e**2)),('bias',e.mean())]:max_metric=max(max_metric,abs(val-d['scores'][name][key]))
assert max_pred<1e-10 and max_metric<1e-10
res={'archive_sha256':hashlib.sha256(raw).hexdigest(),'panel_count':len(d['panel']),'label_count':30*(37500+25000),'max_feature_error':float(max_feature),'max_prediction_error':float(max_pred),'max_coefficient_error':float(max_coef),'max_gradient':float(max_grad),'max_metric_error':float(max_metric),'derivative_l1_amplification':{k:{'min':np.min(v,axis=0).tolist(),'max':np.max(v,axis=0).tolist()} for k,v in gains.items()}}
print(json.dumps(res,indent=2,sort_keys=True))
