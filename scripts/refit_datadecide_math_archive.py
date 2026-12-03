"""Independent local refit from the authenticated CI ZIP, no network or inference."""
import collections, hashlib, json, sys, zipfile
import numpy as np
from scipy.special import expit

def check(train, test, result):
    def weights(rows):
        counts=collections.Counter(tuple(r['run']) for r in rows)
        return np.array([1/(len(counts)*counts[tuple(r['run'])]) for r in rows])
    def features(r):
        x=(np.array(r['history'])-r['origin'])*r['x']/r['origin']/10
        z=np.array(r['history_values']); assert len(x)==5 and max(x)==0 and r['destination']>r['origin']
        slope=(x-x.mean())@z/np.sum((x-x.mean())**2)
        accel=2*np.linalg.lstsq(np.array([np.ones(5),x,x*x]).T,z,rcond=None)[0][2]
        loss=[z[-1,0]]
        lc=loss+[np.log1p(6*r['size']**2*r['x']),np.log(r['size']),r['x']]
        ctr=lc+[slope[0],accel[0],z[-1,1],z[:,1].mean(),slope[1],accel[1]]
        static=ctr+z[-1,2:].tolist(); vel=static+slope[2:].tolist()
        return dict(loss=loss,loss_compute=lc,controls=ctr,static=static,velocity=vel,acceleration=vel+accel[2:].tolist())
    tr=list(map(features,train));te=list(map(features,test));w=weights(train);wt=weights(test)
    y=np.array([r['y'] for r in train]); yy=np.array([r['y'] for r in test]);out={}
    for k in result['coefficients']:
        x=np.array([r[k] for r in tr]);z=np.array([r[k] for r in te]);mu=x.mean(0);sd=x.std(0);sd[sd==0]=1
        feature_error=max(np.max(np.abs(x-np.array([r[k] for r in train]))),np.max(np.abs(z-np.array([r[k] for r in test]))))
        assert feature_error<1e-9
        x=np.column_stack([np.ones(len(x)),(x-mu)/sd]);z=np.column_stack([np.ones(len(z)),(z-mu)/sd]);b=np.zeros(x.shape[1]);R=np.diag([0]+[.01]*(len(b)-1))
        for i in range(100):
            p=expit(x@b);g=x.T@(w*(p-y))+R@b
            if np.linalg.norm(g)<1e-12: break
            H=x.T@((w*p*(1-p))[:,None]*x)+R;b-=np.linalg.solve(H,g)
        else: raise AssertionError('Newton failed')
        p=np.clip(expit(z@b),1e-8,1-1e-8);ll=-wt@(yy*np.log(p)+(1-yy)*np.log1p(-p));err=np.max(np.abs(p-result['predictions'][k]))
        assert err<1e-6 and abs(ll-result['metrics'][k]['logloss'])<1e-7
        out[k]={'feature_error':float(feature_error),'prediction_error':float(err),'logloss_error':float(abs(ll-result['metrics'][k]['logloss'])),'iterations':i,'gradient_norm':float(np.linalg.norm(g))}
    return out

def main():
    raw=open(sys.argv[1],'rb').read();assert hashlib.sha256(raw).hexdigest()=='21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af'
    with zipfile.ZipFile(sys.argv[1]) as z:
        files={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()};d=json.loads(z.read('controlled.json'))
    tr,te=d['train'],d['test'];out={'file_sha256':files,'main':check(tr,te,d),'unseen_size':{}}
    for s,r in d['unseen_size'].items():out['unseen_size'][s]=check([x for x in tr if x['run'][1]!=s],[te[i] for i in r['test_indices']],r['result'])
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=='__main__':main()
