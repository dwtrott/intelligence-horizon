"""Frozen Ada shape replication: raw ZIP, inventory ZIP, output JSON."""
import csv, hashlib, io, json, sys, zipfile
from collections import Counter
import numpy as np
TRAIN=['grpo_n8','grpo_n16','reinforce_ada_n8']; TEST=['grpo_n32','reinforce_ada_n8_normstdtrue']
TASKS=['olympiadbench','minerva_math']; H=100; EPS=1e-6

def logit(p):
    p=np.clip(p,EPS,1-EPS); return np.log(p/(1-p))
def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def ll(y,p):
    p=np.clip(p,EPS,1-EPS); return -y*np.log(p)-(1-y)*np.log1p(-p)
def load(raw,inventory):
    data={}; audit={}
    with zipfile.ZipFile(raw) as z, zipfile.ZipFile(inventory) as iz:
        inv=json.loads(iz.read(iz.namelist()[0])); assert inv['revision']=='a9324366cf9e24e53b8274ba9db92010395812ed'
        for task in TASKS:
            b=z.read(f'reinforce_ada_{task}_passk_all5_20260312.csv'); digest=hashlib.sha256(b).hexdigest(); assert digest==inv['files'][task]['sha256']
            seen={}; duplicates=0
            for r in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))):
                k=int(r['k'])
                if k not in (1,2): continue
                assert r['dataset']==task and r['experiment'] in TRAIN+TEST
                key=(r['experiment'],int(r['step']),k)
                if key in seen: assert seen[key]==r; duplicates+=1
                seen[key]=r
            keys=[(r,t) for r,t,k in seen if k==1]; assert set(keys)=={(r,t) for r,t,k in seen if k==2}
            d={}
            for r,t in keys:
                a,b=seen[r,t,1],seen[r,t,2]; assert a['num_samples']==b['num_samples'] and a['checkpoint_dir']==b['checkpoint_dir']
                p,q=float(a['pass_at_k']),float(b['pass_at_k']); g=2*p-q-p*p
                assert 0<=p<=1 and 0<=q<=1 and -1e-10<=g<=p*(1-p)+1e-10
                d[r,t]=(p,g)
            data[task]=d; audit[task]={'sha256':digest,'coordinates':len(d),'duplicates':duplicates,'num_samples':sorted({int(r['num_samples']) for r in seen.values()}),'shape_range':[min(g for p,g in d.values()),max(g for p,g in d.values())]}
    return data,audit

def rows(data):
    out=[]
    for run in TRAIN+TEST:
        origins=range(250,401,50) if run in TRAIN else range(550,901,50)
        for o in origins:
            past=list(range(o-200,o+1,50)); x=(np.array(past)-o)/H
            y=np.array([data[TASKS[0]][run,t][0] for t in past]); a=y[-1]
            v={name:np.array([data[task][run,t][j] for t in past]) for name,task,j in [('minerva',TASKS[1],0),('target_g',TASKS[0],1),('minerva_g',TASKS[1],1)]}
            f={'step':o/H,'target':a,'target_slope':np.polyfit(x,y,1)[0]}
            for name,series in v.items():
                c=np.polyfit(x,series,2); f.update({name:series[-1],name+'_v':c[1],name+'_a':2*c[0]})
            out.append(dict(run=run,origin=o,destination=o+H,past=past,split='train' if run in TRAIN else 'test',f=f,actual=data[TASKS[0]][run,o+H][0]))
    assert sum(r['split']=='train' for r in out)==12 and sum(r['split']=='test' for r in out)==16
    return out

def weights(rs):
    c=Counter(r['run'] for r in rs); return np.array([len(rs)/len(c)/c[r['run']] for r in rs])
def evaluate(rs):
    tr=[r for r in rs if r['split']=='train']; te=[r for r in rs if r['split']=='test']; assert max(r['destination'] for r in tr)<min(r['origin'] for r in te)
    w=weights(tr); v=weights(te); a=np.array([r['f']['target'] for r in tr]); b=np.array([r['f']['target'] for r in te]); yt=np.array([r['actual'] for r in tr]); y=np.array([r['actual'] for r in te]); inc=logit(yt)-logit(a)
    pred={'persistence':b}; base=['step','target','target_slope']; models={'target_only':['target'],'step_only':['step'],'history':base}
    blocks={'minerva':['minerva'],'target_shape':['target_g'],'precursor_shape':['minerva_g'],'joint_shape':['target_g','minerva_g']}
    for name,block in blocks.items():
        prefix=base if name=='minerva' else base+['minerva','minerva_v','minerva_a']
        for label,suffixes in [('static',['']),('velocity',['','_v']),('curvature',['','_v','_a'])]:
            models[name+'_'+label]=prefix+[k+s for s in suffixes for k in block]
    for name,cols in models.items():
        X=np.array([[r['f'][k] for k in cols] for r in tr]); Z=np.array([[r['f'][k] for k in cols] for r in te]); mu=np.average(X,axis=0,weights=w); sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w)); sd=np.where(sd>1e-12,sd,1)
        X=np.column_stack([np.ones(len(X)),(X-mu)/sd]); Z=np.column_stack([np.ones(len(Z)),(Z-mu)/sd]); beta=np.linalg.solve(X.T@(w[:,None]*X)+np.diag([0]+[1]*len(cols)),X.T@(w*inc)); pred[name]=sig(logit(b)+Z@beta)
    def metrics(p):
        avg=lambda x:float(np.average(x,weights=v)); bins=[]
        for j in range(10):
            m=np.minimum(9,np.floor(p*10))==j
            if m.any(): bins.append([j,int(m.sum()),float(np.average(p[m],weights=v[m])),float(np.average(y[m],weights=v[m]))])
        return {'log_loss':avg(ll(y,p)),'brier':avg((p-y)**2),'bias':avg(p-y),'bins':bins}
    def contrast(u,t):
        q=ll(y,pred[u])-ll(y,pred[t]); by={}; non=[]; ranges=[]
        for run in TEST:
            g=[i for i,r in enumerate(te) if r['run']==run]; keep=g[::2]; by[run]=float(q[g].mean()); non.append(float(q[keep].mean())); z=[float(q[g[j:j+6]].mean()) for j in range(len(g)-5)]; ranges.append([min(z),max(z)])
        return {'macro':float(np.average(q,weights=v)),'by_run':by,'nonoverlap':float(np.mean(non)),'three_horizon_range':np.mean(ranges,axis=0).tolist()}
    pairs=[]
    for name in blocks:
        s=name+'_static'; d=name+'_velocity'; c=name+'_curvature'; anchor='history' if name=='minerva' else 'minerva_curvature'; pairs.extend([(anchor,s),(s,d),(d,c),('persistence',d),('step_only',d)])
    return {'models':models,'metrics':{k:metrics(p) for k,p in pred.items()},'contrasts':{u+'-'+t:contrast(u,t) for u,t in pairs},'predictions':[dict(run=r['run'],origin=r['origin'],destination=r['destination'],actual=float(y[i]),**{k:float(p[i]) for k,p in pred.items()}) for i,r in enumerate(te)]}

if __name__=='__main__':
    data,audit=load(*sys.argv[1:3]); rs=rows(data); result={'audit':audit,'rows':rs,'numpy':np.__version__,**evaluate(rs),'warning':'Previously inspected k=1 outcomes; related RL runs; no general CE or physical compute; sensitivity ranges not CIs.'}
    with open(sys.argv[3],'w') as f: json.dump(result,f,indent=2,allow_nan=False,sort_keys=True); f.write('\n')
