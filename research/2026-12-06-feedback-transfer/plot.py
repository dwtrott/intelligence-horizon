import matplotlib.pyplot as plt,json,numpy as np
from pathlib import Path
p=Path(__file__).parent; j=json.loads((p/'results.json').read_text()); a=j['aggregate']; ranks=[1,2,4]; fig,ax=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
for m in ('pca','balanced'):
    s=[v for v in a if v['method']==m]; label={'pca':'Response PCA','balanced':'Balanced truncation'}[m]
    ax[0].plot(ranks,[v['mean_err'] for v in s],marker='o',label=label); ax[1].plot(ranks,[v['wrong']/v['valid']*100 for v in s],marker='o',label=label); ax[2].plot(ranks,[v['cert']/v['valid']*100 for v in s],marker='o',label=label)
ax[0].set_yscale('log'); ax[0].set_ylabel('Mean sampled loop error'); ax[1].axhline(j['baseline_wrong']/1610*100,linestyle='--',color='gray',label='Isolated-stable baseline'); ax[1].set_ylabel('Incorrect stability forecasts (%)'); ax[2].set_ylabel('Count certificate coverage (%)')
for x in ax: x.set_xticks(ranks); x.set_xlabel('Retained dimensions per module'); x.grid(alpha=.2)
ax[1].legend(fontsize=8); fig.suptitle('Feedback-channel compactification | 10 constructed pairs of trained modules'); fig.savefig(p/'summary.png',dpi=200); fig.savefig(p/'summary-local.svg')
