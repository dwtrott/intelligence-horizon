import hashlib, itertools, json, sys, zipfile
from pathlib import Path
import numpy as np
PIN='8a9f7652b2925a5048e8b090ea587fff317d580007d05d8e5c68784afc7c14e0'
MODELS={'persistence':0,'average':0,'history':5,'static':6,'velocity':7,'acceleration':8}
def features(s,y,p):
    t=(s[-5:]-s[-1])/20
    A=np.column_stack((np.ones(5),t,t*t/2))
    v,a=np.linalg.lstsq(A,y[-5:],rcond=None)[0][1:]
    w,b=np.linalg.lstsq(A,p[-5:],rcond=None)[0][1:]
    return [y[-1],np.mean(y[-5:]),v,a,s[-1]/20,p[-1],w,b]
def enumerate_rows(panel):
    tr=[]; te=[]
    for d in panel:
        s=np.array(d['steps']); y=np.array(d['target']); p=np.array(d['precursor']); assert np.all(np.diff(s)==20)
        for i in range(4,len(s)-2):
            if any(np.min(y[j-2:j+1])>=.25 for j in range(2,i+1)): continue
            dest=tr if d['group']!='base7B' and s[i+2]<=240 else te if d['group']=='base7B' and s[i]>=240 else None
            if dest is None: continue
            x=features(s[:i+1],y[:i+1],p[:i+1]); assert np.array_equal(x,features(s[i-4:i+1],y[i-4:i+1],p[i-4:i+1]))
            hist=y[i-1:i+1]; future=y[i+1:i+3]
            event=int(np.min(y[i-1:i+2])>=.25 or np.min(y[i:i+3])>=.25)
            assert event==int(any(np.min(y[j-2:j+1])>=.25 for j in range(2,i+3)))
            dest.append(dict(run=d['run'],group=d['group'],origin=int(s[i]),destination=int(s[i+2]),x=x,history=hist.tolist(),future=future.tolist(),event=event))
    return tr,te
def predict(train,test,model):
    n=MODELS[model]; X=np.array([r['x'] for r in train]); Z=np.array([r['x'] for r in test]); Y=np.array([r['future'] for r in train])
    if model in ('persistence','average'): return np.repeat(Z[:,[int(model=='average')]],2,axis=1)
    mu=X[:,:n].mean(0); sd=X[:,:n].std(0); sd=np.where(sd>1e-12,sd,1)
    A=np.column_stack((np.ones(len(X)),(X[:,:n]-mu)/sd)); B=np.column_stack((np.ones(len(Z)),(Z[:,:n]-mu)/sd)); D=Y-X[:,[0]]
    reg=np.diag([0]+[1]*n); beta=np.linalg.solve(A.T@A+reg,A.T@D)
    aug=np.vstack((A,np.sqrt(reg))); yy=np.vstack((D,np.zeros((n+1,2))))
    assert np.max(np.abs(beta-np.linalg.lstsq(aug,yy,rcond=None)[0]))<1e-10
    return Z[:,[0]]+B@beta
def probability(hist,paths):
    paths=np.clip(paths,0,1); a,b=hist; u=paths[:,0]>=.25; v=paths[:,1]>=.25
    hits=(a>=.25 and b>=.25)&u | (b>=.25)&u&v
    assert np.array_equal(hits,np.array([min(a,b,c)>=.25 or min(b,c,d)>=.25 for c,d in paths]))
    paired=float(hits.mean()); independent=float(u.mean()*(1 if a>=.25 and b>=.25 else v.mean() if b>=.25 else 0))
    return paired,independent
def ll(y,p):
    p=np.clip(p,1e-12,1-1e-12); return -y*np.log(p)-(1-y)*np.log1p(-p)
def main(src,out):
    with zipfile.ZipFile(src) as z: raw=z.read('one_shot_panel.json')
    assert hashlib.sha256(raw).hexdigest()==PIN
    tr,te=enumerate_rows(json.loads(raw)); assert (len(tr),len(te),sum(r['event'] for r in tr),sum(r['event'] for r in te))==(56,61,0,6)
    trainruns=sorted({r['run'] for r in tr}); testruns=sorted({r['run'] for r in te}); assert len(trainruns)==8 and len(testruns)==5 and not set(trainruns)&set(testruns)
    models={}; y=np.array([r['event'] for r in te]); future=np.array([r['future'] for r in te]); n=len(tr); probs={'frequency':np.full(len(te),.5/(n+1))}
    for m in MODELS:
        residual=[]
        for r in trainruns:
            fit=[a for a in tr if a['run']!=r]; val=[a for a in tr if a['run']==r]
            residual.extend(np.array([a['future'] for a in val])-predict(fit,val,m))
        residual=np.array(residual); assert residual.shape==(56,2)
        pred=predict(tr,te,m); rawprob=np.array([probability(r['history'],p+residual) for r,p in zip(te,pred)])
        for j,k in enumerate((m,m+'_independent')): probs[k]=(n*rawprob[:,j]+.5)/(n+1)
        q=np.clip(pred,0,1); models[m]=dict(residuals=residual.tolist(),future_predictions=q.tolist(),raw_event_probabilities=rawprob.tolist(),future_mse=float(np.mean((q-future)**2)),future_logloss=float(np.mean(ll(future,q))))
    scores={}; by={}; boot=np.array(list(itertools.product(range(5),repeat=5)))
    for m,p in probs.items():
        l=ll(y,p); b=(p-y)**2; c=p-y
        per=np.array([[np.mean(v[[r['run']==run for r in te]]) for v in (l,b,c,p,y)] for run in testruns]); by[m]=per[:,0]
        scores[m]=dict(logloss=float(per[:,0].mean()),brier=float(per[:,1].mean()),bias=float(per[:,2].mean()),mean_probability=float(per[:,3].mean()),event_rate=float(per[:,4].mean()),per_run=per.tolist(),probabilities=p.tolist())
    contrasts={}
    for a,b in [('persistence','average'),('persistence','history'),('history','static'),('static','velocity'),('velocity','acceleration'),('persistence','velocity'),('persistence','acceleration')]+[(m,m+'_independent') for m in MODELS]:
        d=by[a]-by[b]; contrasts[a+'->'+b]=dict(improvement=float(d.mean()),interval=np.percentile(d[boot].mean(1),[2.5,97.5]).tolist(),positive_runs=int((d>0).sum()))
    result=dict(scope='retrospective observed proficiency proxy; no independent-family or untouched holdout claim',panel_sha256=PIN,train=tr,test=te,training_runs=trainruns,test_runs=testruns,models=models,scores=scores,contrasts=contrasts)
    Path(out).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({m:{k:round(v,8) for k,v in s.items() if isinstance(v,float)} for m,s in scores.items()},indent=2)); print(json.dumps(contrasts,indent=2))
if __name__=='__main__': main(*sys.argv[1:])
