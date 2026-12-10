"""Predefined E8 design; pure selection functions independent of training dependencies."""
import math
CONFIGS={'baseline':(1.,1.),'lr2':(2.,1.),'r1half':(1.,.5),'lr2_r1half':(2.,.5)}
POLICIES=('loss','fidelity')
SCREEN_SEEDS=(42,43,44)
CONFIRM_SEEDS=(47,48,49,50,51)

def settings(base,name):
    lr,r1=CONFIGS[name]; hp=dict(base);hp['len_lr']*=lr;hp['coeff_r1']*=r1;return hp

def checkpoint_key(loss,fidelity,epoch,policy):
    if not math.isfinite(loss) or not math.isfinite(fidelity):raise ValueError('nonfinite metric')
    if policy=='loss':return (loss,epoch)
    if policy=='fidelity':return (-fidelity,loss,epoch)
    raise ValueError(policy)

def select(rows):
    expected={(c,p,s) for c in CONFIGS for p in POLICIES for s in SCREEN_SEEDS}; found={}
    for row in rows:
        assert row['split']=='VAL', 'Only validation rows allowed'
        key=(row['config'],row['policy'],int(row['seed']));assert key in expected and key not in found
        v=float(row['conditional_len_fidelity']);assert math.isfinite(v) and 0<=v<=1
        found[key]=v
    assert found.keys()==expected, 'Incomplete screen'
    table=[dict(config=c,policy=p,mean_val_fidelity=sum(found[c,p,s] for s in SCREEN_SEEDS)/len(SCREEN_SEEDS)) for c in CONFIGS for p in POLICIES]
    # Predefined tie order: baseline before interventions; loss before fidelity within each config.
    best=max(table,key=lambda r:round(r['mean_val_fidelity'],10))
    return best,table
