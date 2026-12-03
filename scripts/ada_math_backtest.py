"""Frozen Reinforce-Ada score backtest. Run with raw ZIP, coordinate ZIP, frozen manifest JSON, output JSON."""
import csv, hashlib, io, json, sys, zipfile
from collections import Counter
import numpy as np
EPS=1e-6
TRAIN=['grpo_n8','grpo_n16','reinforce_ada_n8']; TEST=['grpo_n32','reinforce_ada_n8_normstdtrue']
H=100; CUT=525
TASKS=['math500','minerva_math','olympiadbench','aime_hmmt_brumo_cmimc_amc23']
def logit(p):
    p=np.clip(p,EPS,1-EPS); return np.log(p/(1-p))
def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def ll(y,p):
    p=np.clip(p,EPS,1-EPS);return -y*np.log(p)-(1-y)*np.log1p(-p)
def load(path,inventory):
    csv.field_size_limit(12000000); data={}; hashes={}; counts={}
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(inventory) as iz:
        inv=json.loads(iz.read(iz.namelist()[0])); assert inv['revision']=='a9324366cf9e24e53b8274ba9db92010395812ed'
        for t in TASKS:
            name=f'reinforce_ada_{t}_passk_all5_20260312.csv'; raw=z.read(name); hashes[t]=hashlib.sha256(raw).hexdigest(); assert hashes[t]==inv['files'][t]['sha256']; seen={}; dupe=0
            for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
                if int(r['k'])!=1:continue
                key=(r['experiment'],int(r['step'])); assert r['dataset']==t and key[0] in TRAIN+TEST
                if key in seen:
                    assert r==seen[key];dupe+=1
                seen[key]=r
            data[t]={k:float(v['pass_at_k']) for k,v in seen.items()}; assert all(0<=v<=1 for v in data[t].values());counts[t]={'unique':len(seen),'duplicate_rows':dupe,'sample_counts':sorted({int(v['num_samples']) for v in seen.values()})}
    return data,hashes,counts
def manifest(data,pre):
    rows=[]
    for r in TRAIN+TEST:
        s=sorted(set.intersection(*[{t for rr,t in data[k] if rr==r} for k in ['olympiadbench',*pre]]))
        for o in s:
            d=o+H; past=[p for p in s if o-2*H<=p<=o]; split='train' if r in TRAIN and d<=CUT else 'test' if r in TEST and o>CUT else None
            if split and d in s and len(past)>=5 and s[0]<=o-2*H: rows.append(dict(run=r,origin=o,destination=d,past=past,split=split))
    return rows
def features(data,r,pre):
    run,o,past=r['run'],r['origin'],r['past'];assert max(past)==o and min(past)>=o-2*H
    x=(np.array(past)-o)/H
    target=np.array([data['olympiadbench'][run,p] for p in past]); a=target[-1]; slope=np.polyfit(x,target,1)[0]
    vals=[np.array([data[t][run,p] for p in past]) for t in pre]; poly=[np.polyfit(x,v,2) for v in vals]
    return [o/H,a,slope,*[v[-1] for v in vals],*[p[1] for p in poly],*[2*p[0] for p in poly]],a,np.clip(a+slope,EPS,1-EPS),data['olympiadbench'][run,r['destination']]
def weights(rows):
    c=Counter(r['run'] for r in rows);return np.array([len(rows)/len(c)/c[r['run']] for r in rows])
def score(y,p,w):
    avg=lambda a:float(np.average(a,weights=w));bins=[]
    for j in range(10):
        m=(np.minimum(9,np.floor(p*10))==j)
        if m.any():bins.append([j,int(m.sum()),float(np.average(p[m],weights=w[m])),float(np.average(y[m],weights=w[m]))])
    return dict(log_loss=avg(ll(y,p)),brier=avg((p-y)**2),bias=avg(p-y),bins=bins)
def analyze(data,pre):
    rows=manifest(data,pre); tr=[r for r in rows if r['split']=='train'];te=[r for r in rows if r['split']=='test']; assert max(r['destination'] for r in tr)<min(r['origin'] for r in te)
    expected=(11,8) if len(pre)==2 else (12,16);assert (len(tr),len(te))==expected
    def arrays(rows):
        x,a,t,y=zip(*(features(data,r,pre) for r in rows));return tuple(np.array(v) for v in (x,a,t,y))
    x,a,_,yt=arrays(tr);z,b,trend,y=arrays(te);w=weights(tr);v=weights(te);n=len(pre)
    inc=logit(yt)-logit(a);pred={'persistence':b,'trend':trend,'mean_increment':sig(logit(b)+np.average(inc,weights=w))}
    for name,k in [('step',1),('history',3),('static',3+n),('velocity',3+2*n),('curvature',3+3*n)]:
        mu=np.average(x[:,:k],axis=0,weights=w); sd=np.sqrt(np.average((x[:,:k]-mu)**2,axis=0,weights=w));sd=np.where(sd>1e-12,sd,1)
        X=np.column_stack([np.ones(len(x)),(x[:,:k]-mu)/sd]);Z=np.column_stack([np.ones(len(z)),(z[:,:k]-mu)/sd]);reg=np.diag([0]+[1]*k)
        for mode,target,offset in [('level',logit(yt),0),('residual',inc,logit(b))]:
            beta=np.linalg.solve(X.T@(w[:,None]*X)+reg,X.T@(w*target));pred[mode+'_'+name]=sig(offset+Z@beta)
    runs=sorted({r['run'] for r in te}); groups=[np.array([i for i,r in enumerate(te) if r['run']==run]) for run in runs]; contrasts={}
    for mode in ['level','residual']:
        for u,t in [('persistence',mode+'_static'),(mode+'_history',mode+'_static'),(mode+'_static',mode+'_velocity'),(mode+'_velocity',mode+'_curvature')]:
            q=ll(y,pred[u])-ll(y,pred[t]);non=[];blocks=[]
            for g in groups:
                end=-1; keep=[]; block=[]
                for i in g:
                    if te[i]['origin']>=end:keep.append(i);end=te[i]['destination']
                    ids=[j for j in g if te[i]['origin']<=te[j]['origin']<te[i]['origin']+3*H]
                    if te[g[-1]]['origin']>=te[i]['origin']+3*H-50:block.append(float(q[ids].mean()))
                non.append(float(q[keep].mean()));blocks.append(block)
            contrasts[u+'-'+t]={'macro_mean':float(np.average(q,weights=v)),'by_run':dict(zip(runs,[float(q[g].mean()) for g in groups])),'nonoverlap_macro':float(np.mean(non)),'three_horizon_block_range':[float(np.mean([min(b) for b in blocks])),float(np.mean([max(b) for b in blocks]))] if all(blocks) else None}
    return dict(counts={'train':len(tr),'test':len(te),'train_runs':dict(Counter(r['run'] for r in tr)),'test_runs':dict(Counter(r['run'] for r in te))},manifest=rows,metrics={k:score(y,p,v) for k,p in pred.items()},contrasts=contrasts,predictions=[dict(**r,y=float(y[i]),**{k:float(p[i]) for k,p in pred.items()}) for i,r in enumerate(te)])
def emergence(data):
    out={}
    for c in [.4,.5]:
        d={}
        for run in TRAIN+TEST:
            pts=sorted((t,p) for (r,t),p in data['olympiadbench'].items() if r==run);first=next((b[0] for a,b in zip(pts,pts[1:]) if a[1]>=c and b[1]>=c),None)
            origins=[t for t,p in pts if p<c and (first is None or t<first) and t+H<=pts[-1][0]];d[run]={'first_confirmation':first,'risk_origins':len(origins),'positive_origins':sum(first is not None and t<first<=t+H for t in origins),'left_boundary_above':pts[0][1]>=c}
        out[str(c)]=d
    return out
if __name__=='__main__':
    data,hashes,counts=load(*sys.argv[1:3]); frozen=json.load(open(sys.argv[3]))
    for k in ('primary','reduced'):
        assert manifest(data,frozen['scenarios'][k]['precursors'])==frozen['scenarios'][k]['manifest']
    result=dict(hashes=hashes,source_counts=counts,numpy=np.__version__,primary=analyze(data,['math500','minerva_math']),reduced=analyze(data,['minerva_math']),emergence=emergence(data),warning='Step-only; dependent RL runs, conditional block ranges not CIs; no event classifier. Aggregate pass@1 scoring, no item-level outcomes.')
    open(sys.argv[4],'w').write(json.dumps(result,indent=2,allow_nan=False)+'\n')
