"""Exploratory causal ordinal / leverage-gated transfer; see frozen protocol."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from cross_family_transfer import arrays,COORD,GROUP,HASHES,COLS
from baseline_specificity import audit,logit,sig

def ranks(rows,history):
    x,h,_=arrays(rows); z,_,_=arrays(history)
    out=[]; keep=[]; counts=[]
    for i,r in enumerate(rows):
        d=r['destination']-r['origin']; idx=[j for j,s in enumerate(history) if s['run']==r['run'] and r['origin']-4*d<=s['origin']<=r['origin']]
        if len(idx)<3: continue
        assert len({history[j]['origin'] for j in idx})==len(idx)
        assert any(history[j]['origin']==r['origin'] for j in idx)
        v=x[i].copy()
        for k in (0,4,5,6):
            a=z[idx,k]; v[k]=(np.sum(a<x[i,k])-np.sum(a>x[i,k]))/len(a)
        v[1]=np.log(d/r['origin']); out.append(v); keep.append(i); counts.append(len(idx))
    return np.asarray(out),np.asarray(keep,dtype=int),counts

def prepare(p):
    tr,te=p['train'],p['test']; assert all(max(r['history'])==r['origin']<r['destination'] for r in tr+te)
    assert all(s['destination']<r['origin'] for r in te for s in tr if s['run']==r['run'])
    xr,i,c=ranks(tr,tr); zr,j,e=ranks(te,tr+te)
    for rows,hist,mat,ids in ((tr,tr,xr,i),(te,tr+te,zr,j)):
        for v,k in zip(mat,ids):
            r=rows[k]; prefix=[s for s in hist if s['origin']<=r['origin'] and s['run']==r['run']]
            got,_,_=ranks([r],prefix); assert np.array_equal(v,got[0])
    return dict(train=tr,test=te,matched_train=[tr[k] for k in i],matched_test=[te[k] for k in j],rank_train=xr,rank_test=zr,rank_counts=[c,e])

def fit(tr,te,x,z):
    _,h,a=arrays(tr); _,k,b=arrays(te); y=(logit([r['y'] for r in tr])-logit(a))/h
    p={'persistence':b,'mean_rate':sig(logit(b)+k*y.mean())}; diag={}
    for name,cols in COLS.items():
        xx=x[:,cols]; zz=z[:,cols]; mu=xx.mean(0); sd=xx.std(0); sd=np.where(sd>1e-12,sd,1)
        X=np.column_stack([np.ones(len(x)),(xx-mu)/sd]); Z=np.column_stack([np.ones(len(z)),(zz-mu)/sd]); A=np.linalg.inv(X.T@X+np.diag([0]+[1]*len(cols)))
        beta=A@X.T@y; inc=k*(Z@beta); lev=lambda M:np.sum((M@A)*M,axis=1); t=lev(X).max(); l=lev(Z)
        hard=(l<=t).astype(float); soft=np.minimum(1,t/np.maximum(l,1e-15))
        for suffix,weight in (('',1),('_hard',hard),('_soft',soft)): p[name+suffix]=sig(logit(b)+weight*inc)
        diag[name]=dict(threshold=float(t),median=float(np.median(l)),outside=float(np.mean(l>t)),mean_soft_weight=float(soft.mean()),by_run={r:float(np.mean(l[np.array([s['run']==r for s in te])]>t)) for r in sorted({s['run'] for s in te})})
        assert np.allclose(p[name+'_hard'][l>t],b[l>t])
    p['residual_static']=p['static']; horizon=(te[0]['destination']-te[0]['origin'])*COORD[te[0]['run']]
    out=audit(te,p,GROUP,COORD,horizon)
    out['contrasts']={a+'->'+b:audit(te,{'persistence':p[a],'residual_static':p[b]},GROUP,COORD,horizon)['against_persistence']['residual_static'] for a,b in [('history','static'),('static','velocity'),('velocity','curvature'),('history_soft','static_soft'),('static_soft','velocity_soft'),('velocity_soft','curvature_soft')]}
    return dict(n_train=len(tr),n_test=len(te),diagnostics=diag,audit=out,origins=[[r['run'],r['origin'],r['destination']] for r in te])

def main(a,b,out):
    raw=[Path(p).read_bytes() for p in (a,b)]; assert [hashlib.sha256(r).hexdigest() for r in raw]==HASHES
    o,z=map(json.loads,raw); panels={n:prepare(p) for n,p in [('olmo',o['variants']['common_window']),('zgcm',z)]}
    fits={}
    for s,d in [('olmo','zgcm'),('zgcm','olmo')]:
        q,r=panels[s],panels[d]; variants={}
        for name,tr,te,x,v in [('raw_full',q['train'],r['test'],None,None),('raw_matched',q['matched_train'],r['matched_test'],None,None),('ordinal',q['matched_train'],r['matched_test'],q['rank_train'],r['rank_test'])]:
            variants[name]=fit(tr,te,arrays(tr)[0] if x is None else x,arrays(te)[0] if v is None else v)
        fits[s+'->'+d]=variants
    result=dict(status='exploratory_known_outcomes',input_sha256=HASHES,numpy=np.__version__,rank_counts={n:p['rank_counts'] for n,p in panels.items()},fits=fits)
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
