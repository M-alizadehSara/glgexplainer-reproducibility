"""E8.1: audit existing E6-R histories without fitting or selecting new test models."""
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASETS=('BAMultiShapes','Mutagenicity','HIN')

def audit(source,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]
    fig,axs=plt.subplots(3,2,figsize=(10,8.4))
    for i,ds in enumerate(DATASETS):
        for seed in range(42,47):
            p=source/ds/f'seed_{seed}'
            h=pd.read_csv(p/'history.csv'); m=pd.read_csv(p/'metrics.csv').set_index('split')
            b=h.loc[h.val_loss.idxmin()]; v=h.sort_values(['val_fidelity','val_loss','epoch'],ascending=[False,True,True]).iloc[0]
            assert int(b.epoch)==int(m.loc['VAL','best_epoch'])
            assert np.isclose(b.val_fidelity,m.loc['VAL','conditional_len_fidelity'],atol=1e-6)
            assert np.isfinite(h[['train_loss','val_loss','train_fidelity','val_fidelity']]).all().all()
            rows.append(dict(dataset=ds,seed=seed,epochs_run=len(h),stop_reason=m.loc['VAL','stop_reason'],loss_best_epoch=int(b.epoch),loss_best_val_loss=b.val_loss,loss_best_val_fidelity=b.val_fidelity,peak_val_fidelity=v.val_fidelity,peak_val_fidelity_epoch=int(v.epoch),potential_val_gain=v.val_fidelity-b.val_fidelity,loss_best_test_fidelity=m.loc['TEST','conditional_len_fidelity'],loss_best_test_purity=m.loc['TEST','purity'],val_test_gap=m.loc['VAL','conditional_len_fidelity']-m.loc['TEST','conditional_len_fidelity']))
            l,=axs[i,0].plot(h.epoch,h.val_loss,label=str(seed),lw=1,alpha=.85); axs[i,0].scatter(b.epoch,b.val_loss,color=l.get_color(),s=14)
            l,=axs[i,1].plot(h.epoch,100*h.val_fidelity,lw=1,alpha=.8); axs[i,1].scatter(b.epoch,100*b.val_fidelity,color=l.get_color(),s=14)
        axs[i,0].set_ylabel(ds+'\nValidation loss'); axs[i,1].set_ylabel('Validation fidelity (%)')
        axs[i,0].set_yscale('log'); axs[i,1].set_ylim(0,103)
        for ax in axs[i]: ax.set_xlabel('Epoch'); ax.grid(alpha=.2)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,title='Seed',loc='upper center',ncol=5,frameon=False);fig.tight_layout(rect=(0,0,1,.94));
    for ext in ['pdf','png']:fig.savefig(out/f'convergence.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    df=pd.DataFrame(rows);df.to_csv(out/'per_seed.csv',index=False)
    summary=df.groupby('dataset',sort=False).agg(n_runs=('seed','size'),mean_epochs=('epochs_run','mean'),mean_best_epoch=('loss_best_epoch','mean'),mean_loss_selected_val_fidelity=('loss_best_val_fidelity','mean'),mean_peak_val_fidelity=('peak_val_fidelity','mean'),mean_potential_val_gain=('potential_val_gain','mean'),n_with_peak_gain=('potential_val_gain',lambda x:int((x>1e-6).sum())),mean_test_fidelity=('loss_best_test_fidelity','mean'),mean_val_test_gap=('val_test_gap','mean'),n_epoch_limit=('stop_reason',lambda x:int((x=='epoch_limit').sum()))).reset_index()
    summary.to_csv(out/'summary.csv',index=False);print(summary.to_string(index=False))
    (out/'provenance.json').write_text(json.dumps({'source':'E6-R saved histories and metrics','n_runs':len(df),'note':'Peak validation fidelity is retrospective; historical peak weights were not saved and peak test performance is unknown. Dots denote min-loss checkpoints.'},indent=2))
    return df,summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('results/extension_refinement_corrected'));p.add_argument('--out',type=Path,default=Path('results/extension_training_audit'));a=p.parse_args();audit(a.source,a.out)
