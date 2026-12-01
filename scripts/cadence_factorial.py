"""Known-outcome cadence/compute factorial; protocol 22611083."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from cross_family_transfer import arrays,COORD,HASHES
from support_aware_transfer import fit

def prepare(rows,history):
    X,_,_=arrays(rows); Z,_,_=arrays(history)
    out=[]; mats={k:[] for k in ('raw','dense','grid')}; record=[]
    for i,r in enumerate(rows):
        unit=COORD[r['run']]; t=r['origin']*unit
        past={s['origin']*unit:j for j,s in enumerate(history) if s['run']==r['run'] and s['origin']*unit<=t}
        assert len(past)==sum(s['run']==r['run'] and s['origin']*unit<=t for s in history)
        grid=[max((p for p in past if p<=t-j*10**11),default=-10**30) for j in range(3)]
        if len(set(grid))!=3 or any(t-j*10**11-p>5*10**10 for j,p in enumerate(grid)): continue
        dense=sorted(p for p in past if p>=t-25*10**10)
        assert grid[0]==t and set(grid)<=set(dense)
        out.append(r); mats['raw'].append(X[i].copy()); record.append([r['run'],r['origin'],grid,len(dense)])
        for name,pts in [('dense',dense),('grid',grid)]:
            v=X[i].copy(); a=Z[[past[p] for p in pts]]
            for k in (0,4,5,6): v[k]=(np.sum(a[:,k]<v[k])-np.sum(a[:,k]>v[k]))/len(a)
            mats[name].append(v)
    return out,{k:np.asarray(v) for k,v in mats.items()},record

def main(a,b,out):
    raw=[Path(p).read_bytes() for p in (a,b)]; assert [hashlib.sha256(r).hexdigest() for r in raw]==HASHES
    o,z=map(json.loads,raw); panels={}; records={}; saturation={}
    for n,p in [('olmo',o['variants']['common_window']),('zgcm',z)]:
        panels[n]={}; records[n]={}; saturation[n]={}
        for split in ('train','test'):
            h=p['train'] if split=='train' else p['train']+p['test']
            rows,mats,rec=prepare(p[split],h)
            for i,r in enumerate(rows):
                rr,mm,_=prepare([r],[s for s in h if s['run']==r['run'] and s['origin']<=r['origin']])
                assert len(rr)==1 and all(np.array_equal(mats[k][i],mm[k][0]) for k in mats)
            panels[n][split]=(rows,mats); records[n][split]=rec
            saturation[n][split]={k:dict(mean_abs=np.mean(np.abs(v[:,[0,4,5,6]]),axis=0).tolist(),unique=[len(set(v[:,j])) for j in (0,4,5,6)]) for k,v in mats.items() if k!='raw'}
    fits={}; effects={}
    for s,d in [('olmo','zgcm'),('zgcm','olmo')]:
        tr,X=panels[s]['train']; te,Z=panels[d]['test']; key=s+'->'+d; f={}
        for rep in X:
            for coord in ('absolute','relative'):
                x=X[rep].copy(); z=Z[rep].copy()
                if coord=='relative':
                    for rows,m in ((tr,x),(te,z)): m[:,1]=[np.log((r['destination']-r['origin'])/r['origin']) for r in rows]
                f[rep+'_'+coord]=fit(tr,te,x,z)
        fits[key]=f; effects[key]={}
        for m in ('history','static','velocity','curvature'):
            v=lambda r,c:f[r+'_'+c]['audit']['metrics'][m]['macro']
            effects[key][m]={'relative_minus_absolute':{r:v(r,'relative')-v(r,'absolute') for r in X},'rank_minus_raw':{r:{c:v(r,c)-v('raw',c) for c in ('absolute','relative')} for r in ('dense','grid')},'interaction':{r:(v(r,'relative')-v(r,'absolute'))-(v('raw','relative')-v('raw','absolute')) for r in ('dense','grid')}}
    result=dict(status='exploratory_known_outcomes',input_sha256=HASHES,numpy=np.__version__,records=records,saturation=saturation,fits=fits,effects=effects)
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main(*sys.argv[1:])
