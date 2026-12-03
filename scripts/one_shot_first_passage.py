import hashlib,json,math,itertools,sys
from pathlib import Path
import numpy as np

def main(panel,path,out):
    def read(p,sha):
        b=Path(p).read_bytes(); assert hashlib.sha256(b).hexdigest()==sha; return json.loads(b)
    panel=read(panel,'8a9f7652b2925a5048e8b090ea587fff317d580007d05d8e5c68784afc7c14e0')
    d=read(path,'b41769ddd0175dba2708ead2f04dae1e5542614e5fd86bdc78ca9d41a2f575ab')
    runs={r['run']:r for r in panel}; assert len(runs)==13
    for r in panel: assert r['steps']==list(range(0,r['steps'][-1]+1,20))
    def audit(rows):
        first=[]; current=[]; detail=[]
        for i,r in enumerate(rows):
            p=runs[r['run']]; t=r['origin']//20; y=p['target']; assert p['steps'][t]==r['origin']
            assert y[t-1:t+1]==r['history'] and y[t+1:t+3]==r['future']
            if y[t]<.25: current.append(i)
            if all(z<.25 for z in y[:t+1]): first.append(i)
            step=next((20*j for j,z in enumerate(y) if z>=.25),None)
            detail.append(dict(run=r['run'],origin=r['origin'],first_observed_step=step))
        return first,current,detail
    tr,tc,_=audit(d['train']); te,ec,detail=audit(d['test']); assert set(te)<=set(ec)
    groups=sorted({d['test'][i]['run'] for i in te})
    first_by_run={r:next((s for s,z in zip(runs[r]['steps'],runs[r]['target']) if z>=.25),None) for r in sorted(runs)}
    result=dict(train_first=len(tr),train_current=len(tc),test_first=len(te),test_current=len(ec),first_by_run=first_by_run,excluded_reentry=[detail[i] for i in ec if i not in te],test_runs=len(groups),events={})
    for name,op in [('entry',any),('repeat',all)]:
        ys=[int(op(z>=.25 for z in d['test'][i]['future'])) for i in te]
        masks=[[k for k,i in enumerate(te) if d['test'][i]['run']==g] for g in groups]
        def agg(a): return np.array([np.mean([a[k] for k in m]) for m in masks])
        ev=dict(positive=sum(ys),train_positive=sum(int(op(z>=.25 for z in d['train'][i]['future'])) for i in tr),coordinates=[dict(**detail[i],y=y) for i,y in zip(te,ys)],run_counts=[[g,len(m),sum(ys[k] for k in m)] for g,m in zip(groups,masks)],scores={},contrasts={})
        if not te: result['events'][name]=ev; continue
        ev['event_rate']=float(agg(ys).mean()); ev['distinct_positive_runs']=sum(any(ys[k] for k in m) for m in masks)
        losses={}
        for model,m in d['models'].items():
            pred=np.asarray(m['future_predictions']); residual=np.asarray(m['residuals']); assert pred.shape==(61,2) and residual.shape==(56,2)
            paths=np.clip(pred[te,None,:]+residual[None,:,:],0,1)>=.25
            reduce=np.any if name=='entry' else np.all
            p=(reduce(paths,axis=2).sum(axis=1)+.5)/57
            check=[(sum(op(min(1,max(0,float(x)+float(z)))>=.25 for x,z in zip(pred[i],r)) for r in residual)+.5)/57 for i in te]
            assert np.array_equal(p,check)
            y=np.array(ys); l=-y*np.log(p)-(1-y)*np.log1p(-p); losses[model]=agg(l)
            assert max(abs(float(a)-(-math.log(float(b) if c else 1-float(b)))) for a,b,c in zip(l,p,ys))<1e-14
            bins=[]
            for a,b in zip([0,.1,.25,.5,.75],[.1,.25,.5,.75,1]):
                k=(p>=a)&(p<b); bins.append([a,b,int(k.sum()),float(p[k].mean()) if k.any() else None,float(y[k].mean()) if k.any() else None])
            ev['scores'][model]=dict(logloss=float(agg(l).mean()),brier=float(agg((p-y)**2).mean()),bias=float(agg(p-y).mean()),mean_p=float(agg(p).mean()),probabilities=p.tolist(),bins_origin_weighted=bins,earliest_origin_logloss=float(np.mean([l[m[0]] for m in masks])),last_eligible_origin_logloss=float(np.mean([l[m[-1]] for m in masks])))
        if 2<=len(groups)<=5:
            boot=np.array(list(itertools.product(range(len(groups)),repeat=len(groups))))
            ev['bootstrap_replicates']=len(boot)
            for a,b in [('static','velocity'),('velocity','acceleration'),('persistence','velocity'),('average','velocity')]:
                diff=losses[a]-losses[b]; ev['contrasts'][a+'->'+b]=dict(improvement=float(diff.mean()),interval=np.percentile(diff[boot].mean(axis=1),[2.5,97.5]).tolist(),positive_runs=int((diff>0).sum()))
        result['events'][name]=ev
    Path(out).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
