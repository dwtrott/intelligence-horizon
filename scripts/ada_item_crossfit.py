"""Item-group cross-fit; see protocols/ada_item_crossfit.md."""
import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import ada_item_transfer as a

def subset(r,m):
    return dict(run=r['run'],origin=r['origin'],**{k:r[k][m] for k in ('x','y','offset','weak')},**({'pred':{k:v[m] for k,v in r['pred'].items()}} if 'pred' in r else {}))

def main(directory,output):
    p,tr,te=a.load(directory)
    aid=next(iter(a.ARCHIVES))
    with zipfile.ZipFile(Path(directory)/('github-actions-artifact-'+aid+'.zip')) as z:
        d=json.loads(z.read(z.namelist()[0]))
    ids=sorted(next(f['counts'] for k,f in d['files'].items() if '/olympiadbench/' in k))
    group=np.array([int(hashlib.sha256(k.encode()).hexdigest(),16)%5 for k in ids])
    assert len(group)==675
    train=a.rows(p,tr,tr,a.TRAIN_ORIGINS)
    fits=[a.fit([subset(r,group!=g) for r in train]) for g in range(5)]
    result={'archives':a.ARCHIVES,'group_sizes':np.bincount(group).tolist(),'fits':fits,'variants':{}}
    for nref in (2,3):
        test=a.rows(p,tr,te,a.TEST_ORIGINS)
        times=list(range(50,251,50))
        refs=[]
        for q in tr[:nref]:
            v=np.stack([p[q]['olympiadbench',t] for t in times]); dv,da=a.deriv(times,v)
            refs.append(np.stack([v[0],v[-1],dv,da],axis=1))
        ref=np.mean(refs,axis=0)
        for r in test:
            r['x'][:,9:]=ref
            r['pred']={k:np.full(len(group),np.nan) for k in ['persistence',*a.MODELS]}
        for g,f in enumerate(fits):
            rs=[subset(r,group==g) for r in test]
            a.predict(rs,f)
            for r,s in zip(test,rs):
                for k,v in s['pred'].items(): r['pred'][k][group==g]=v
        assert all(np.isfinite(v).all() for r in test for v in r['pred'].values())
        groups={'all':test,'strict_disjoint':[r for r in test if r['origin'] in (550,900)],**{r:[v for v in test if v['run']==r] for r in te}}
        results={k:{'all':a.summary(v),'weak':a.summary(v,True)} for k,v in groups.items()}
        contrasts=[('persistence','source_curvature'),('minerva_curvature','source_static'),('source_static','source_velocity'),('source_velocity','source_curvature'),('minerva_curvature','source_curvature')]
        sensitivity={}
        for weak in (False,True):
            for name,sets in [('leave_group',[[subset(r,group!=g) for r in test] for g in range(5)]),('leave_adjacent',[[r for r in test if r['origin'] not in (o,o+50)] for o in a.TEST_ORIGINS[::2]])]:
                scores=[a.summary(rs,weak)['metrics'] for rs in sets]
                sensitivity[name+('_weak' if weak else '_all')]={b+' - '+c:[float(s[b]['item_ll']-s[c]['item_ll']) for s in scores] for b,c in contrasts}
        result['variants'][str(nref)]={'results':results,'sensitivity':sensitivity}
    result['warning']='Unseen fitting items, not unseen reference items. Already inspected outcomes. No independent family or population CIs.'
    Path(output).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__': main(*sys.argv[1:])
