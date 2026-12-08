"""Reproduce black-box gain identification, using archived trained weights."""
import argparse, json, math
from pathlib import Path
import numpy as np

METHODS = ('central', 'richardson', 'inverse')
HS = (.01, .05, .2, .5)
ETAS = (1e-5, 1e-3, 1e-2)
GAINS = np.arange(.45, 1.06, .10)
Z = np.exp(2j*np.pi*np.arange(256)/256)

def rho(A):
    return np.max(np.abs(np.linalg.eigvals(A)))

def measure(W, h, eta, rng):
    # Columns are selective pulses; 4n evaluations for each method.
    noise = rng.uniform(-eta, eta, (4,*W.shape))
    a = np.tanh(h*W)
    b = np.tanh(h*W/2)
    y = np.stack([a,a,a,a]) + noise
    # Signed observations: symmetry flips the sign of negative-pulse noise,
    # which has the same distribution. Use common random numbers.
    d = (y[0]+y[1])/(2*h)
    central = y.mean(axis=0)/h
    rich = (4*(2*b+noise[2]+noise[3])/h-d)/3
    lo,hi = y.max(axis=0)-eta,y.min(axis=0)+eta
    assert np.all(lo <= a+1e-15) and np.all(hi >= a-1e-15)
    if np.any(lo <= -1) or np.any(hi >= 1):
        # Point estimate remains available; no certificate.
        inv = np.arctanh(np.clip(y.mean(axis=0),-1+1e-12,1-1e-12))/h
        radius = np.inf
    else:
        L,U = np.arctanh(lo)/h,np.arctanh(hi)/h
        inv = (L+U)/2
        radius = np.linalg.norm((U-L)/2)
        assert np.linalg.norm(inv-W,2) <= radius+1e-12
    return (central,rich,inv),radius

def study(inputs):
    rng = np.random.default_rng(20261206)
    rows = []
    eye = np.eye(8)
    for item in inputs['weights']:
        W = np.array(item['W'],dtype=float)
        true = 1/rho(W)
        stable = GAINS < true
        for eta in ETAS:
            for h in HS:
                for trial in range(30):
                    estimates, radius = measure(W,h,eta,rng)
                    for method,A in zip(METHODS,estimates):
                        threshold = 1/rho(A)
                        pred = GAINS < threshold
                        cert = np.zeros(len(GAINS),dtype=bool)
                        if method=='inverse' and np.isfinite(radius):
                            for k,g in enumerate(GAINS):
                                vals = np.linalg.svd(Z[:,None,None]*eye-g*A,compute_uv=False)
                                lower = vals[:,-1].min()-np.pi/256
                                cert[k] = lower > g*radius
                        rows.append(dict(seed=item['seed'],h=h,eta=eta,trial=trial,method=method,
                            true=float(true),estimate=float(threshold),error=float(abs(threshold-true)),
                            operator=float(np.linalg.norm(A-W,2)),wrong=int(np.sum(pred!=stable)),
                            certified=int(cert.sum()),cert_wrong=int(np.sum(cert & (pred!=stable)))))
    return rows

def summarize(rows):
    groups=[]
    for eta in ETAS:
        for h in HS:
            group={'eta':eta,'h':h}
            for m in METHODS:
                r=[x for x in rows if x['eta']==eta and x['h']==h and x['method']==m]
                group[m]=dict(mae=float(np.mean([x['error'] for x in r])),
                    operator=float(np.mean([x['operator'] for x in r])),wrong=sum(x['wrong'] for x in r),
                    certified=sum(x['certified'] for x in r),cert_wrong=sum(x['cert_wrong'] for x in r),n=len(r))
            groups.append(group)
    rng=np.random.default_rng(20261207)
    paired={}
    for m in ('central','richardson'):
        r=np.array([x['error'] for x in rows if x['method']==m]).reshape(-1,30)
        s=np.array([x['error'] for x in rows if x['method']=='inverse']).reshape(-1,30)
        d=r-s
        idx=rng.integers(0,30,(2000,len(d),30))
        b=d[np.arange(len(d))[None,:,None],idx].mean(axis=(1,2))
        paired[m]=dict(mean=float(d.mean()),ci=np.quantile(b,[.025,.975]).tolist())
    per_seed=[]
    for seed in sorted(set(x['seed'] for x in rows)):
        r=[x for x in rows if x['seed']==seed]
        per_seed.append(dict(seed=seed,true=r[0]['true'],**{m:float(np.mean([x['error'] for x in r if x['method']==m])) for m in METHODS}))
    return dict(groups=groups,paired=paired,per_seed=per_seed)

def plot(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for m in METHODS:
        for eta,style in zip(ETAS,('-', '--', ':')):
            r=[x for x in summary['groups'] if x['eta']==eta]
            ax[0].loglog(HS,[x[m]['mae'] for x in r],style,marker='o',label=f'{m}, {eta:g}')
    ax[0].set(xlabel='Pulse amplitude',ylabel='Mean absolute critical-gain error',title='Equal oracle-call budget')
    ax[0].legend(fontsize=7,ncol=2)
    for eta in ETAS:
        r=[x for x in summary['groups'] if x['eta']==eta]
        ax[1].plot(HS,[x['inverse']['certified']/(7*x['inverse']['n']) for x in r],marker='o',label=f'{eta:g}')
    ax[1].set(xlabel='Pulse amplitude',ylabel='Certified fraction',title='Inverse-model stability certificate',ylim=(0,1.03))
    ax[1].legend(title='Noise bound')
    for ext in ('png','svg'):
        fig.savefig(out/f'results.{ext}',dpi=200)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path(__file__).resolve().parents[1]/'2026-12-06-flip-oscillatory'/'inputs.json');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=study(json.loads(a.inputs.read_text()));summary=summarize(rows)
    (a.out/'results.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
    plot(summary,a.out)
    print(json.dumps(summary,separators=(',',':')))
