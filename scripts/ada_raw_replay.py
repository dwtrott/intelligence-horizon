"""Replay frozen held-out forecasts from authenticated count archives; no refitting.
Usage: python ada_raw_replay.py COVERAGE FROZEN_FIT ZIP1 ZIP2 OUTPUT
FROZEN_FIT may be the committed compact fit or the verified full local fit.
"""
import hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np

HASHES={'grpo_n32':'120629ba4a422d5c5d1dbf12474169aa8a2622d0498d67a53af8f34616f0dca0','reinforce_ada_n8_normstdtrue':'c4a47071ebb3e96f27eef13f6c91fab2364747fb7ed296761d79c0931101cf2a'}
COV='f630495c07deeb22c69093250861bb9692514901103aa7450fbb20a66c21d2f3'
FIT='c43460c85c12fc7e02ee1a435135670d8d3ba311'
FULL='37ce658711e21f32a10d426af06c521ac75fc79a168d9e9e29cec34a7dd5e288'
REV='60221d1033262a41896415e41fff07b5205490c5'

def sha(b): return hashlib.sha256(b).hexdigest()
def ll(y,p): return -y*np.log(p)-(1-y)*np.log1p(-p)
def compare(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)
def shift(p,s): return 1/(1+np.exp(-np.log(p/(1-p))-s))
def metrics(y,p):
    return dict(log_loss=float(np.mean(ll(y,p))),squared_error=float(np.mean((y-p)**2)),bias=float(np.mean(p-y)))

def main(cov,fit,archives,out):
    b=Path(cov).read_bytes(); assert sha(b)==COV
    meta={e['path']:e['metadata'] for e in json.loads(b)['files'] if e['split']=='test'}
    b=Path(fit).read_bytes(); assert sha(b)==FULL or hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==FIT
    params=json.loads(b)['parameters']; panels={}; rows=[]; seen=set(); total=0
    for path in archives:
        b=Path(path).read_bytes(); j=json.loads(zipfile.ZipFile(path).read('heldout.json')); run=j['run']
        assert sha(b)==HASHES[run] and run not in seen and j['fit_blob']==FIT and j['coverage_sha256']==COV and j['revision']==REV and j['split']=='test'
        seen.add(run); assert set(j['files'])=={p for p in meta if p.startswith(run+'/')}
        data={}
        for p,e in j['files'].items():
            _,task,t,_=p.split('/'); t=int(t.split('_')[-1]); c=e['counts']; ids=sorted(c)
            assert e['metadata']==meta[p] and e['n']==64 and all(type(v)==int and 0<=v<=64 for v in c.values())
            assert panels.setdefault(task,ids)==ids and len(ids)=={'minerva_math':272,'olympiadbench':675}[task]
            data[task,t]=np.array([c[k] for k in ids],float); total+=64*len(ids)
        assert [r['origin'] for r in j['rows']]==list(range(550,901,50))
        for r in j['rows']:
            o=r['origin']; ts=list(range(o-200,o+1,50)); assert r['past']==ts and r['destination']==o+100
            x=(np.array(ts)-o)/100; X=np.column_stack([x**0,x,x*x]); W=np.linalg.solve(X.T@X,X.T); W[2]*=2
            p=np.stack([data['minerva_math',t] for t in ts])/64; y=np.stack([data['olympiadbench',t] for t in ts])/64
            a=y[-1].mean(); target=data['olympiadbench',o+100]/64
            f=dict(step=o/100,target=a,minerva=p[-1].mean(),target_slope=float((x-x.mean())@y.mean(axis=1)/sum((x-x.mean())**2)))
            for k,w in zip(('v','a'),W[1:]):
                d=w@p; raw=np.mean(d*d); noise=np.mean((w*w)@(p*(1-p)/63)); f.update({k:d.mean(),'u'+k:raw,'e'+k:raw-noise,'noise_'+k:noise})
            for k,v in f.items(): compare(v,r['features'][k])
            compare(target.mean(),r['actual']); shifts={'persistence':0.}
            for k,m in params.items(): shifts[k]=float(m['beta'][0]+np.dot(m['beta'][1:],(np.array([f[c] for c in m['columns']])-m['mean'])/m['scale']))
            detail={}; preds={}
            for k,s in shifts.items():
                pred=shift(a,s); q=shift((64*y[-1]+.5)/65,s); compare(pred,r['predictions'][k]); preds[k]=float(pred)
                ag=metrics(target.mean(),pred); it=metrics(target,q); bins=[]
                for key in ag: compare(ag[key],r['metrics'][k]['aggregate'][key]); compare(it[key],r['metrics'][k]['item'][key])
                for i in range(10):
                    mask=(q*10).astype(int)==i
                    if mask.any(): bins.append(dict(bin=i,n=int(mask.sum()),prediction_sum=float(q[mask].sum()),actual_sum=float(target[mask].sum())))
                for orig,new in zip(r['metrics'][k]['item_bins'],bins):
                    for key in new: compare(orig[key],new[key])
                assert len(bins)==len(r['metrics'][k]['item_bins'])
                detail[k]=dict(aggregate=ag,item=it,item_bins=bins)
            rows.append(dict(run=run,origin=o,destination=o+100,actual=float(target.mean()),predictions=preds,metrics=detail))
    assert seen==set(HASHES) and len(rows)==16 and total==1627392
    def summarize(rs):
        out={}
        for k in rows[0]['predictions']:
            d={level:{m:float(np.mean([r['metrics'][k][level][m] for r in rs])) for m in ('log_loss','squared_error','bias')} for level in ('aggregate','item')}
            bins=np.zeros((10,3))
            for r in rs:
                for b in r['metrics'][k]['item_bins']: bins[b['bin']]+=[b['n'],b['prediction_sum'],b['actual_sum']]
            d['item_ece']=float(abs(bins[:,1]-bins[:,2]).sum()/bins[:,0].sum()); out[k]=d
        return out
    subsets={'all':rows,'strict_disjoint':[r for r in rows if r['origin'] in (550,900)],'nonoverlap':[r for r in rows if r['origin'] in (550,650,750,850)]}
    subsets.update({run:[r for r in rows if r['run']==run] for run in HASHES})
    summary={k:summarize(v) for k,v in subsets.items()}
    result=dict(archive_sha256=HASHES,fit_blob=FIT,coverage_sha256=COV,rows=rows,summary=summary,files=52,responses=total,warning='Paired sensitivity across two related runs and disjoint windows, not population confidence intervals. No test fitting. Item ECE uses fixed equal-width bins.')
    Path(out).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__': main(sys.argv[1],sys.argv[2],sys.argv[3:5],sys.argv[5])
