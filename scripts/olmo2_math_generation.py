"""Frozen 13B generation forecast, protocols/olmo2_math_generation_score_blind.md."""
import hashlib, json, sys
import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
SHA='546f4086b360c99dd839e0aa9ad22ccac871f9a6dc5581a372d06d72a126550b'
MODEL='allenai/OLMo-2-1124-13B'
TASKS={'paloma_c4_en':'logits_per_byte_corr','minerva_math_500':'exact_match','gsm8k':'exact_match','mmlu_elementary_mathematics':'acc_per_char','mmlu_formal_logic':'acc_per_char'}
TRAIN=[t for t in range(32000,236001,4000) if t!=224000]+list(range(260000,304001,4000))
TEST=list(range(416000,456001,4000))+[464000,468000,472000]+list(range(496000,548001,4000))
def history(t): return list(range(t-16000,t+1,4000))
def load(path):
    with open(path,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    cols=['model_path','model','model_type','model_revision','step','task','primary_metric','primary_score','logits_per_byte_corr','num_instances']
    tab=pq.read_table(path,columns=cols,filters=[('model_path','=',MODEL),('model_type','=','intermediate'),('task','in',list(TASKS))])
    d={}
    for r in tab.to_pylist():
        if r['primary_metric']!=TASKS[r['task']]: continue
        assert r['model']=='peteish13-highlr' and r['model_revision'].startswith('stage1-step')
        t=int(r['step']); assert t==r['step'] and r['model_revision'].startswith('stage1-step'+str(t)+'-')
        k=(t,r['task']); assert k not in d
        d[k]=r
    common={t for t,_ in d if all((t,k) in d for k in TASKS)}
    assert len(common)==146
    eligible=[t for t in range(16000,548001,4000) if set(history(t)+[t+16000])<=common]
    assert [t for t in eligible if t+16000<=320000]==TRAIN
    assert [t for t in eligible if t-16000>=400000]==TEST
    steps=sorted({s for t in TRAIN+TEST for s in history(t)+[t+16000]})
    panel={}
    for t in steps:
        v=[]
        for task in TASKS:
            r=d[t,task]; p=float(r['primary_score']); assert np.isfinite(p)
            if task=='paloma_c4_en':
                assert p>=0 and abs(p-float(r['logits_per_byte_corr']))<1e-10, 'Paloma loss metric gate failed'
            else:
                assert 0<=p<=1 and r['num_instances']=={'minerva_math_500':500,'gsm8k':1319,'mmlu_elementary_mathematics':378,'mmlu_formal_logic':126}[task]
            v.append(p)
        panel[t]=v
    return panel
def features(panel,t):
    x=(np.array(history(t))-t)/4000
    z=np.array([panel[s] for s in history(t)])
    v=(x-x.mean())/sum((x-x.mean())**2); A=np.c_[np.ones(5),x,x*x/2]
    a=np.linalg.pinv(A)[2]; W=np.linalg.solve(A.T@A+np.diag([0,.1,1]),A.T)
    np.testing.assert_allclose([v.sum(),v@x,a.sum(),a@x,a@(x*x/2)],[0,1,0,0,1],atol=1e-10)
    slope=v@z; acc=a@z; smooth=W@z
    c=[z[-1,0],np.log1p(6*13e9*t*8388608),z[-1,1],z[:,1].mean(),slope[0],acc[0],slope[1],acc[1]]
    s=c+z[-1,2:].tolist(); vel=s+slope[2:].tolist(); sl=c+smooth[0,2:].tolist(); sv=sl+smooth[1,2:].tolist()
    return {'controls':c,'static':s,'velocity':vel,'acceleration':vel+acc[2:].tolist(),'smooth_level':sl,'smooth_velocity':sv,'smooth_acceleration':sv+smooth[2,2:].tolist(),'mean':z[:,1].mean(),'persistence':z[-1,1],'trend':z[-1,1]+4*slope[1]},[float(np.abs(v).sum()),float(np.abs(a).sum()),float(np.abs(W[1]).sum()),float(np.abs(W[2]).sum())]
def fit(X,Z,y):
    mu=X.mean(0); sd=X.std(0); sd[sd==0]=1; X=np.c_[np.ones(len(X)),(X-mu)/sd]; Z=np.c_[np.ones(len(Z)),(Z-mu)/sd]; b=np.zeros(X.shape[1]); R=np.diag([0]+[.01]*(len(b)-1))
    for i in range(100):
        p=expit(X@b); g=X.T@(p-y)/len(y)+R@b
        if np.linalg.norm(g)<1e-12: break
        b-=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)/len(y)+R,g)
    else: raise RuntimeError('nonconvergence')
    return expit(Z@b),{'coef':b.tolist(),'mean':mu.tolist(),'sd':sd.tolist(),'gradient_norm':float(np.linalg.norm(g))}
def main():
    panel=load(sys.argv[1]); tr=[]; te=[]
    for t in TRAIN+TEST:
        f,norms=features(panel,t)
        # A stripped panel must give identical features: no future rows accessible.
        assert f==features({s:panel[s] for s in history(t)},t)[0]
        r={'origin':t,'destination':t+16000,'y':panel[t+16000][1],'features':f}
        (tr if t in TRAIN else te).append(r)
    assert len(tr)==63 and len(te)==28
    assert not {s for t in TRAIN for s in history(t)+[t+16000]} & {s for t in TEST for s in history(t)+[t+16000]}
    y=np.array([r['y'] for r in tr]); z=np.array([r['y'] for r in te]); P={}; fits={}
    for k in tr[0]['features']:
        if k in ['mean','persistence','trend']: p=np.array([r['features'][k] for r in te])
        else: p,fits[k]=fit(np.array([r['features'][k] for r in tr]),np.array([r['features'][k] for r in te]),y)
        P[k]=np.clip(p,1e-8,1-1e-8)
    L={k:-(z*np.log(p)+(1-z)*np.log1p(-p)) for k,p in P.items()}
    metrics={k:{'logloss':float(L[k].mean()),'brier':float((z*(1-p)**2+(1-z)*p*p).mean()),'bias':float((p-z).mean())} for k,p in P.items()}
    rng=np.random.default_rng(20261203); draw=(rng.integers(len(te)-8+1,size=(20000,4,1))+np.arange(8)).reshape(20000,32)[:,:len(te)]
    contrasts={}
    for a,b in [('controls','static'),('static','velocity'),('velocity','acceleration'),('controls','acceleration'),('controls','smooth_level'),('smooth_level','smooth_velocity'),('smooth_velocity','smooth_acceleration'),('controls','smooth_acceleration')]:
        delta=L[a]-L[b]; contrasts[a+' - '+b]={'mean':float(delta.mean()),'block_interval':np.quantile(delta[draw].mean(1),[.025,.975]).tolist()}
    print(json.dumps({'source_sha256':SHA,'panel':panel,'train':tr,'test':te,'metrics':metrics,'contrasts':contrasts,'fits':fits,'predictions':{k:p.tolist() for k,p in P.items()},'derivative_l1_raw_velocity_raw_acceleration_smooth_velocity_smooth_acceleration':norms},sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
