import collections,itertools,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np

def main(archive,pred,out):
    archive,pred,out=map(Path,(archive,pred,out));out.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af'
    with zipfile.ZipFile(archive) as z: rows=json.loads(z.read('controlled.json'))['train']
    rr=json.loads(pred.read_text()); assert len(rows)==352 and len(rr)==149
    lookup={(r['run'],r['origin']):r for r in rr}; assert len(lookup)==len(rr)
    strata=collections.defaultdict(list)
    for r in rows:
        k=('|'.join(r['run']),r['origin'])
        if k in lookup:
            a=lookup[k]; assert a['y']==r['y'] and a['group']=='|'.join(r['run'][:2]); assert max(r['history'])==r['origin']<r['destination']
            strata[(r['run'][0],r['run'][1],r['size'],r['run'][3],r['origin'],r['destination'])].append(a)
    assert len(strata)==69 and sum(map(len,strata.values()))==149 and min(map(len,strata.values()))>=2
    def prob(a,b):
        a,b=np.clip([a,b],1e-8,1-1e-8);return float(a*(1-b)/(a*(1-b)+(1-a)*b))
    records=[]
    for k,v in sorted(strata.items()):
        pairs=list(itertools.combinations(sorted(v,key=lambda a:a['run']),2));w=1/len(pairs)
        for a,b in pairs:
            q=prob(a['y'],b['y']); p={n:prob(a['pred'][n],b['pred'][n]) for n in a['pred']};p['constant']=.5
            records.append(dict(stratum=list(k),group=a['group'],runs=[a['run'],b['run']],w=w,q=q,p=p))
    g=np.array([r['group'] for r in records]);w=np.array([r['w'] for r in records]);q=np.array([r['q'] for r in records]);assert np.isclose(w.sum(),69)
    metrics={};loss={};non_tie=np.abs(q-.5)>1e-12
    for k in records[0]['p']:
        p=np.array([r['p'][k] for r in records]);ll=-q*np.log(p)-(1-q)*np.log1p(-p);loss[k]=ll
        agreement=np.where(abs(p-.5)<1e-12,.5,((p-.5)*(q-.5)>0).astype(float))
        metrics[k]={'logloss':float(np.average(ll,weights=w)),'brier':float(np.average(p*p+q*(1-2*p),weights=w)),'bias':float(np.average(p-q,weights=w)),'order_agreement':float(np.average(agreement[non_tie],weights=w[non_tie]))}
    groups=np.unique(g);mass=np.array([w[g==k].sum() for k in groups]);rng=np.random.default_rng(20261203);samples=rng.integers(len(groups),size=(20000,len(groups)))
    contrasts={}
    for a,b in [('additive','interactions'),('null','interactions'),('historical','interactions'),('constant','interactions'),('persistence','interactions')]:
        d=loss[a]-loss[b];v=np.array([np.sum(w[g==k]*d[g==k]) for k in groups]);boot=v[samples].sum(1)/mass[samples].sum(1)
        contrasts[a+'-'+b]=[float(np.average(d,weights=w)),*np.quantile(boot,[.025,.975]).tolist()]
    summary={'input_predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest(),'strata':len(strata),'pairs':len(records),'non_tied_pairs':int(non_tie.sum()),'groups':len(groups),'metrics':metrics,'contrasts':contrasts}
    for name,o in [('summary',summary),('pairs',records)]: (out/(name+'.json')).write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,sort_keys=True))
if __name__=='__main__':main(*sys.argv[1:])
