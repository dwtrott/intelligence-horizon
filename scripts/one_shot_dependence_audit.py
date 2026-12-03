import json, sys, numpy as np
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text()); te=r['test']; y=np.array([x['event'] for x in te]); mask=np.array([x['history'][-1]>=.25 for x in te]); one=np.array([min(x['history'])>=.25 for x in te]); assert not y[~mask].any()
res=dict(eligible=int(mask.sum()),one_step_possible=int(one.sum()),positive=int(y[mask].sum()),total=len(y),models={})
for m,d in r['models'].items():
    p=np.array(r['scores'][m]['probabilities']); loss=-y*np.log(p)-(1-y)*np.log1p(-p); bounds=[]
    for x,mu in zip(te,d['future_predictions']):
        u,v=(np.clip(np.array(mu)+np.array(d['residuals']),0,1)>=.25).mean(0)
        if x['history'][-1]<.25: lo=hi=0
        elif min(x['history'])>=.25: lo=hi=u
        else: lo,hi=max(0,u+v-1),min(u,v)
        bounds.append((lo,hi))
    b=np.array(bounds); raw=np.array(d['raw_event_probabilities']); assert np.all(raw>=b[:,[0]]-1e-12) and np.all(raw<=b[:,[1]]+1e-12)
    res['models'][m]=dict(conditional_origin_weighted_loss=float(loss[mask].mean()),mean_raw_interval_width=float(np.diff(b[mask],axis=1).mean()),max_raw_interval_width=float(np.diff(b,axis=1).max()),bounds=b.tolist())
Path(sys.argv[2]).write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
