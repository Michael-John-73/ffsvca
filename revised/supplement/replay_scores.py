"""We assessed calibration size and checked the bootstrap tail probabilities on the CPU."""
import os
# We fixed the thread count to preserve the summation order for the regeneration intervals.
os.environ['OPENBLAS_NUM_THREADS'] = '4'
import sys
from pathlib import Path
from recount_matched import recount, expect

base = Path(__file__).resolve().parent
sys.path.insert(0,str(base/"src"))
import pandas as pd
import numpy as np
import external as ex, learned, matched_analysis, analyse_main, secondary, mechanism, bootstrap_checks

def threshold_stability(root,tmp):
    from external import require
    import analyse_main as core
    def read(path):
        return pd.read_csv(path,float_precision='round_trip')
    raw,c,t=core.load_data(root)
    data=raw[core.NONE,0][:,c]
    test=raw[core.NONE,0][:,t]
    ref=read(root/'results/main/calibration_size.csv').set_index(['alpha','seed','n_cal'])
    rng=np.random.default_rng(42)
    detail=[]
    for s in range(5):
        for n in core.SIZES:
            for percent in (5,10,1):
                blocks=np.stack([rng.choice(data[s],size=n,replace=False) for _ in range(100)])
                if percent!=5: continue
                k=core.rank(n,percent)
                cut=np.sort(blocks,axis=1)[:,k-1]
                fpr=(test[s][None,:]>cut[:,None]).mean(axis=1)
                check=ref.loc[(.05,s,n)]
                require(abs(fpr.mean()-check.none_fpr)<1e-12 and abs(fpr.std()-check.none_sd)<1e-12,"E4 mismatch")
                detail.append(dict(n_cal=n,seed=s,rank=k,threshold_mean=float(cut.mean()),
                                   threshold_sd=float(cut.std()) if n<500 else 0,clean_fpr_sd=float(check.none_sd)))
    table=pd.DataFrame(detail)
    table.to_csv(tmp/'threshold_stability.csv',index=False)
    return table

def finite_bootstrap(run,dest):
    t=pd.read_csv(run/'results/main/tests_pooled.csv',float_precision='round_trip')
    expect(len(t)==51,'Pooled test grid')
    d=t[['alpha','attack_id','bootstrap_tail','bootstrap_draws','valid','p_boot_holm','p_boot_reject']].copy()
    for budget,part in t.groupby('alpha'):
        expect(len(part)==17 and (part.bootstrap_draws==20000).all(),'Bootstrap grid')
        x=np.where(part.valid,(part.bootstrap_tail+1)/(part.bootstrap_draws+1),1.0)
        idx=np.argsort(x)
        adjusted=np.empty(len(x))
        adjusted[idx]=np.minimum(1.0,np.maximum.accumulate(x[idx]*np.arange(len(x),0,-1)))
        expect(((adjusted<=.05)==part.p_boot_reject).all(),'Decision changed')
        if budget==.05:
            expect(abs(adjusted.min()-17/20001)<1e-13,'Incorrect minimum')
        d.loc[part.index,'plus_one']=x
        d.loc[part.index,'plus_one_holm']=adjusted
        d.loc[part.index,'plus_one_reject']=adjusted<=.05
    d.to_csv(dest/'bootstrap_sensitivity.csv',index=False)
