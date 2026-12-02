"""Exploratory raw-score item forecast transfer, see protocols/ada_item_transfer.md.
Usage: OPENBLAS_NUM_THREADS=1 python ada_item_transfer.py ARCHIVE_DIR OUTPUT_JSON
"""
import hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

ARCHIVES = {
    '15560621636': 'b0f2893e7892744051e697432a83b2abeeca7bdf6b5fbce17dca632f4c966c3e',
    '15561477218': '4245ce02ffe87681c1753e49af52acc40859c5506e2f528dbe6ffd9e4450ac5d',
    '15561885504': 'd8bedcb16297ad6042b6d47294bb29c4e1ed3a1280c3b1a51936355be2f3e652',
    '15562140459': '120629ba4a422d5c5d1dbf12474169aa8a2622d0498d67a53af8f34616f0dca0',
    '15561622115': 'c4a47071ebb3e96f27eef13f6c91fab2364747fb7ed296761d79c0931101cf2a',
}
MODELS = {'base':4,'own_dynamics':6,'static_minerva':7,'minerva_velocity':8,'minerva_curvature':9,'source_static':11,'source_velocity':12,'source_curvature':13}
FEATURES = ['step','item_origin','target_origin','target_velocity','item_velocity','item_curvature','minerva_origin','minerva_velocity','minerva_curvature','source_start','source_end','source_velocity','source_curvature']
TRAIN_ORIGINS = list(range(250,401,50))
TEST_ORIGINS = list(range(550,901,50))

def load(directory):
    panels, ids, train, test = {}, {}, [], []
    for aid, expected in ARCHIVES.items():
        path = Path(directory)/('github-actions-artifact-'+aid+'.zip')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist())==1
            d=json.loads(z.read(z.namelist()[0]))
        assert d['coverage_sha256']=='f630495c07deeb22c69093250861bb9692514901103aa7450fbb20a66c21d2f3'
        r=d['run']; assert r not in panels
        panels[r]={}
        if d['split']=='train': train.append(r)
        else:
            assert d['split']=='test' and d['fit_blob']=='c43460c85c12fc7e02ee1a435135670d8d3ba311'
            assert [x['origin'] for x in d['rows']]==TEST_ORIGINS
            test.append(r)
        for name,f in d['files'].items():
            run,task,step,_=name.split('/'); assert run==r and f['n']==64
            keys=sorted(f['counts']); assert len(keys)=={'olympiadbench':675,'minerva_math':272}[task]
            if task not in ids: ids[task]=keys
            assert ids[task]==keys
            c=[f['counts'][k] for k in keys]; assert all(type(x) is int and 0<=x<=64 for x in c)
            key=(task,int(step.split('_')[-1])); assert key not in panels[r]
            panels[r][key]=np.array(c,dtype=float)/64
    assert len(train)==3 and len(test)==2
    return panels,sorted(train),sorted(test)

def deriv(times,values):
    x=(np.asarray(times)-times[-1])/100
    a=np.column_stack([np.ones(len(x)),x,x*x]); w=np.linalg.solve(a.T@a,a.T)
    return w[1]@values,2*w[2]@values

def rows(panels,train,dests,origins):
    output=[]
    for r in dests:
        refs=[q for q in train if q!=r]
        assert len(refs)==(2 if r in train else 3)
        times=list(range(50,251,50)); ref=[]
        for q in refs:
            p=np.stack([panels[q]['olympiadbench',t] for t in times]); v,a=deriv(times,p)
            ref.append(np.stack([p[0],p[-1],v,a],axis=1))
        ref=np.mean(ref,axis=0)
        for o in origins:
            assert times[-1]<=o
            t=list(range(o-200,o+1,50)); assert max(t)==o
            p=np.stack([panels[r]['olympiadbench',u] for u in t]); m=np.stack([panels[r]['minerva_math',u] for u in t]).mean(axis=1)
            v,a=deriv(t,p); mv,ma=deriv(t,m); ones=np.ones(p.shape[1])
            x=np.column_stack([o*ones,p[-1],p[-1].mean()*ones,v.mean()*ones,v,a,m[-1]*ones,mv*ones,ma*ones,ref])
            y=panels[r]['olympiadbench',o+100]
            offset=logit((64*p[-1]+.5)/65)
            weak=np.all(p[-3:]<=6/64,axis=0)
            output.append(dict(run=r,origin=o,x=x,y=y,offset=offset,weak=weak))
    return output

def fit(train):
    x=np.concatenate([r['x'] for r in train]); y=np.concatenate([r['y'] for r in train]); off=np.concatenate([r['offset'] for r in train]); mu=x.mean(axis=0); sd=x.std(axis=0); sd=np.where(sd>0,sd,1.)
    models={}
    for name,k in MODELS.items():
        z=np.column_stack([np.ones(len(y)),(x[:,:k]-mu[:k])/sd[:k]])
        def fun(b):
            eta=off+z@b
            return np.mean(np.logaddexp(0,eta)-y*eta)+.05*np.dot(b[1:],b[1:]), z.T@(expit(eta)-y)/len(y)+np.r_[0,.1*b[1:]]
        opt=minimize(fun,np.zeros(k+1),jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':1000})
        grad=float(np.max(np.abs(fun(opt.x)[1]))); assert grad<1e-7,(name,opt.message,grad)
        models[name]={'b':opt.x.tolist(),'objective':float(opt.fun),'gradient_inf':grad}
    return {'mean':mu.tolist(),'std':sd.tolist(),'models':models}

def ll(y,p): return -y*np.log(p)-(1-y)*np.log1p(-p)

def predict(rows,fitted):
    mu=np.array(fitted['mean']); sd=np.array(fitted['std'])
    for r in rows:
        r['pred']={'persistence':expit(r['offset'])}
        for name,k in MODELS.items():
            z=np.column_stack([np.ones(len(r['y'])),(r['x'][:,:k]-mu[:k])/sd[:k]])
            r['pred'][name]=expit(r['offset']+z@fitted['models'][name]['b'])

def summary(rows,weak=False):
    masks=[r['weak'] if weak else np.ones(len(r['y']),dtype=bool) for r in rows]
    yy=[r['y'][m] for r,m in zip(rows,masks)]; y=np.concatenate(yy); assert len(y)>0
    result={'n':len(y),'origins':len(rows),'metrics':{}}
    for name in ['persistence',*MODELS]:
        pp=[r['pred'][name][m] for r,m in zip(rows,masks)]; p=np.concatenate(pp)
        bins=np.minimum(9,(10*p).astype(int)); ece=0.; cal=[]
        for i in range(10):
            ix=bins==i; n=int(ix.sum()); mp=float(p[ix].mean()) if n else None; my=float(y[ix].mean()) if n else None
            if n: ece+=n*abs(mp-my)/len(y)
            cal.append([n,mp,my])
        ya=np.array([v.mean() for v in yy if len(v)]); pa=np.array([v.mean() for v in pp if len(v)])
        result['metrics'][name]=dict(item_ll=float(ll(y,p).mean()),item_mse=float(np.mean((y-p)**2)),item_bias=float(np.mean(p-y)),item_ece=float(ece),calibration_bins=cal,aggregate_ll=float(ll(ya,pa).mean()),aggregate_bias=float(np.mean(pa-ya)))
    return result

def main(directory,output):
    p,tr,te=load(directory); train=rows(p,tr,tr,TRAIN_ORIGINS); test=rows(p,tr,te,TEST_ORIGINS)
    fitted=fit(train); predict(train,fitted); predict(test,fitted)
    groups={'all':test,'strict_disjoint':[r for r in test if r['origin'] in (550,900)],**{r:[v for v in test if v['run']==r] for r in te}}
    results={k:{'all':summary(v),'weak':summary(v,True)} for k,v in groups.items()}
    contrasts=[('static_minerva','minerva_velocity'),('minerva_velocity','minerva_curvature'),('source_static','source_velocity'),('source_velocity','source_curvature'),('minerva_curvature','source_curvature'),('persistence','source_curvature')]
    sensitivities={}
    for weak in (False,True):
        s=[]
        for o in TEST_ORIGINS[::2]:
            rs=[r for r in test if r['origin'] not in (o,o+50)]; m=summary(rs,weak)['metrics']
            s.append({a+' - '+b:m[a]['item_ll']-m[b]['item_ll'] for a,b in contrasts})
        sensitivities['weak' if weak else 'all']={k:[min(v[k] for v in s),max(v[k] for v in s)] for k in s[0]}
    result=dict(archives=ARCHIVES,features=FEATURES,train_runs=tr,test_runs=te,train_origins=TRAIN_ORIGINS,test_origins=TEST_ORIGINS,fit=fitted,training=summary(train),test=results,leave_two_adjacent_origins_out=sensitivities,per_origin=[dict(run=r['run'],origin=r['origin'],all=summary([r]),weak=summary([r],True)) for r in test],warning='Exploratory reanalysis of previously evaluated raw proxy; same items across configurations, source reference prefix <= origin but assumes offline availability. No independent-family/scale/novel reasoning or calibrated event claims. Block ranges descriptive, not confidence intervals.')
    Path(output).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
