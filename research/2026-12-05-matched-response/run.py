import json, sys, importlib.util
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
prior=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'2026-12-05-recurrent-distillation'/'run.py'
spec=importlib.util.spec_from_file_location('prior',prior); p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
MODES=['final','immediate','odd','paired','split']
def student(seed,mode,t):
    torch.manual_seed(seed); m=p.Net(24); opt=torch.optim.Adam(m.parameters(),lr=.003); gen=torch.Generator().manual_seed(seed+1000)
    for ep in range(8):
        for ix in torch.randperm(len(p.tr),generator=gen).split(64):
            i=p.tr[ix.numpy()]; x=p.X[i]; y=p.y[i]; z=m(x)
            loss=F.cross_entropy(z[:,-1],y)+.3*F.cross_entropy(z[:,2:].reshape(-1,10),y[:,None].expand(-1,6).reshape(-1))
            pulse=p.pulse(x,2,seed*100000+ep*100+int(ix[0])); zp,zm=m(x+pulse),m(x-pulse)
            with torch.no_grad(): t0,tp,tm=t(x),t(x+pulse),t(x-pulse)
            loss+=.25*sum(F.mse_loss(p.center(a[:,-1]),p.center(b[:,-1])) for a,b in [(z,t0),(zp,tp),(zm,tm)])/3
            eplus=p.center(zp-tp)[:,2:]; eminus=p.center(zm-tm)[:,2:]
            odd=(eplus-eminus)/2; even=(eplus+eminus)/2
            if mode=='immediate': loss+=odd[:,0].square().mean()
            if mode=='odd': loss+=odd.square().mean()
            if mode=='paired': loss+=odd.square().mean()+even.square().mean()
            if mode=='split': loss+=.5*(odd.square().mean()+even.square().mean())
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
def main():
    rows=[]; teachers=[]; x=p.X[p.te]; y=p.y[p.te]
    for ts in [71,83,97]:
        t=p.train(ts,'teacher'); teacher_acc=float((t(x)[:,-1].argmax(-1)==y).float().mean()); teachers.append({'teacher':ts,'accuracy':teacher_acc})
        for mode in MODES:
            ms=[student(ss,mode,t) for ss in [17,29]]
            with torch.no_grad():
                for row,amp in [(2,.25),(4,.25),(4,.5)]:
                    pulse=p.pulse(x,row,940+row)*(amp/.25); tp=p.center(t(x+pulse)); tm=p.center(t(x-pulse)); sp=torch.stack([p.center(m(x+pulse)) for m in ms]); sm=torch.stack([p.center(m(x-pulse)) for m in ms]); ep=(sp-tp)[:,:,row:]; em=(sm-tm)[:,:,row:]; odd=(ep-em)/2; even=(ep+em)/2
                    assert torch.allclose((ep.square().mean()+em.square().mean())/2,odd.square().mean()+even.square().mean(),rtol=1e-6)
                    logits=torch.stack([m(x)[:,-1] for m in ms]); acc=(logits.argmax(-1)==y).float().mean(1)
                    rows.append(dict(teacher=ts,mode=mode,row=row,amp=amp,seed_mse=odd.square().mean((1,2,3)).tolist(),seed_even_mse=even.square().mean((1,2,3)).tolist(),seed_accuracy=acc.tolist(),ensemble_mse=float(odd.mean(0).square().mean()),ensemble_even_mse=float(even.mean(0).square().mean()),ensemble_accuracy=float((logits.mean(0).argmax(-1)==y).float().mean())))
        print('teacher complete',ts,flush=True)
        (root/'partial.json').write_text(json.dumps({'teachers':teachers,'student_seeds':[17,29],'rows':rows,'split':[len(p.tr),len(p.va),len(p.te)]},indent=2)+'\n')
    result={'teachers':teachers,'student_seeds':[17,29],'rows':rows,'split':[len(p.tr),len(p.va),len(p.te)]}
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(8,4)); xx=np.arange(len(MODES));
    for j,(row,amp) in enumerate([(2,.25),(4,.25),(4,.5)]):
        vals=[np.sqrt(np.mean([v['ensemble_mse'] for v in rows if v['mode']==m and v['row']==row and v['amp']==amp])) for m in MODES]; ax.bar(xx+(j-1)*.25,vals,.24,label=f'row {row}, amplitude {amp}')
    ax.set_xticks(xx,MODES); ax.set_ylabel('Signed response RMSE (logits)'); ax.legend(); fig.tight_layout(); fig.savefig(root/'results.svg'); fig.savefig(root/'results.png',dpi=160)
if __name__=='__main__': main()
