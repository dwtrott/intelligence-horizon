"""Exploratory two-way coefficient transfer on pinned prior forecast archives."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from baseline_specificity import audit,logit,sig,BATCH
ZRUN='view-bench-pretrain-tokenstep-20260922-v1'
COORD=dict(BATCH,**{ZRUN:4194304})
GROUP={'ej79z38y':'7B','9o6ojvac':'32B','0ttgnsmq':'32B',ZRUN:'ZGCM'}
HASHES=['807bc12e3a5e774275bfe242751fd46da2d6c99ff7dc220fb57fef04629fb549','94e75f6863e5b45a72398b1b15cd2cf43461d21a81ad07171a3a7fd49f67797c']
COLS={'target':[2],'target_history':[2,3],'history':[0,1,2,3],'static':[0,1,2,3,4],'velocity':[0,1,2,3,4,5],'curvature':[0,1,2,3,4,5,6]}
def arrays(rows):
    h=np.array([(r['destination']-r['origin'])*COORD[r['run']]/1e11 for r in rows]); assert np.all(h==h[0])
    x=[]
    for r,d in zip(rows,h):
        assert max(r['history'])==r['origin']<r['destination']
        f=r['features']; assert f[2]==r['persist']
        x.append([f[0],np.log(r['origin']*COORD[r['run']]),f[2],f[3]/d,f[5],f[7]/d,f[9]/d**2])
    return np.array(x),h,np.array([r['persist'] for r in rows])
def fit(tr,te):
    x,h,a=arrays(tr); z,k,b=arrays(te); y=(logit([r['y'] for r in tr])-logit(a))/h
    p={'persistence':b,'mean_rate':sig(logit(b)+k*y.mean())}; diag={}
    for name,cols in COLS.items():
        xx=x[:,cols]; zz=z[:,cols]; mu=xx.mean(0); sd=xx.std(0); sd=np.where(sd>1e-12,sd,1)
        X=np.column_stack([np.ones(len(x)),(xx-mu)/sd]); Z=np.column_stack([np.ones(len(z)),(zz-mu)/sd]); A=np.linalg.inv(X.T@X+np.diag([0]+[1]*len(cols)))
        beta=A@X.T@y; p[name]=sig(logit(b)+k*(Z@beta)); lev=lambda M:np.sum((M@A)*M,axis=1); threshold=lev(X).max()
        diag[name]=dict(mean=mu.tolist(),scale=sd.tolist(),coefficients=beta.tolist(),max_train_leverage=float(threshold),by_run={r:dict(median=float(np.median(lev(Z)[m])),fraction_above=float(np.mean(lev(Z)[m]>threshold))) for r in sorted({s['run'] for s in te}) for m in [np.array([s['run']==r for s in te])]})
    horizon=(te[0]['destination']-te[0]['origin'])*COORD[te[0]['run']]
    p['residual_static']=p['static']
    out=audit(te,p,GROUP,COORD,horizon)
    out['contrasts']={a+'->'+b:audit(te,{'persistence':p[a],'residual_static':p[b]},GROUP,COORD,horizon)['against_persistence']['residual_static'] for a,b in [('history','static'),('static','velocity'),('velocity','curvature'),('mean_rate','static')]}
    out['by_run']={r:audit([s for s in te if s['run']==r],{n:v[m] for n,v in p.items()},GROUP,COORD,horizon)['metrics'] for r in sorted({s['run'] for s in te}) for m in [np.array([s['run']==r for s in te])]}
    return dict(n_train=len(tr),n_test=len(te),diagnostics=diag,audit=out)
def main(a,b,out):
    raw=[Path(p).read_bytes() for p in (a,b)]; assert [hashlib.sha256(r).hexdigest() for r in raw]==HASHES
    o,z=map(json.loads,raw); panels={'olmo':o['variants']['common_window'],'zgcm':z}; assert [(len(p['train']),len(p['test'])) for p in panels.values()]==[(31,236),(33,30)]
    for p in panels.values():
        for r in p['test']:
            assert all(s['destination']<r['origin'] for s in p['train'] if s['run']==r['run'])
    result=dict(status='exploratory_nominal_metric_transfer',input_sha256=HASHES,numpy=np.__version__,fits={s+'->'+d:fit(panels[s]['train'],panels[d]['test']) for s in panels for d in panels})
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
