import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
a=.5; rows=[]
for k in np.linspace(0,1.2,121):
    A=np.array([[a,0],[k,a]]);B=A.T;P=B@A
    r=float(np.linalg.eigvalsh(P)[-1]);analytic=(2*a*a+k*k+k*np.sqrt(k*k+4*a*a))/2
    assert abs(r-analytic)<1e-12
    x=np.ones(2)
    for n in range(200000):
        q=np.tanh(B@np.tanh(A@x))
        if np.max(abs(q-x))<1e-13:break
        x=q
    # At equality, convergence is only algebraic; do not infer nonzero fixed point from residual.
    if abs(k-.75)<1e-12: amp=None
    else:
        assert np.max(abs(np.tanh(B@np.tanh(A@x))-x))<1e-12
        amp=float(np.linalg.norm(x));assert (amp>1e-6)==(k>.75)
    rows.append({'k':float(k),'floquet':r,'amplitude':amp,'iterations':n+1})
(out/'critical.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
plt.rcParams['svg.hashsalt']='ih-switched-critical';fig,ax=plt.subplots(1,2,figsize=(10,4));x=[r['k'] for r in rows];ax[0].plot(x,[r['floquet'] for r in rows]);ax[0].axhline(1,ls='--');ax[0].axvline(.75,ls=':');ax[0].set(xlabel='Shear k',ylabel='Largest two-step multiplier',title='Frozen maps stable; switching critical');ax[1].plot(x,[np.nan if r['amplitude'] is None else r['amplitude'] for r in rows]);ax[1].axvline(.75,ls=':');ax[1].set(xlabel='Shear k',ylabel='Norm of nonzero fixed point',title='Bounded tanh period map');fig.tight_layout();fig.savefig(out/'critical.svg',metadata={'Date':None});plt.close(fig)
print('121 points checked; critical k=.75; critical point iteration deliberately omitted from amplitude plot')
