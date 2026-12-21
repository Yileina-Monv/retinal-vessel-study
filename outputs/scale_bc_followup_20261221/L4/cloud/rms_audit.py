"""Inspect rounding in the local mixed-precision RMS intervention, by encoder cut."""
from pathlib import Path
import numpy as np,pandas as pd
DATA=Path('/content/continuation')
stats=[]
for tag in ['I27','M27']:
    a=pd.read_csv(DATA/'evidence'/f'ops_local_{tag}.csv',float_precision='round_trip')
    vals=a.set_index(['uid','site','scale']).unstack()
    names=[k[5:] for k in a if k.startswith('base_')]
    assert len(names)==34
    for name in names+['all']:
        chosen=names if name=='all' else [name]
        target=np.concatenate([vals['base_'+k].min(axis=1) for k in chosen])
        absolute=np.concatenate([(vals['observed_'+k][1]-vals['observed_'+k][1.5]).abs() for k in chosen])
        rel=absolute/np.maximum(1e-7,target)
        j=rel.argmax()
        stats.append(dict(tag=tag,layer=name,pairs=len(rel),median=np.median(rel),p95=np.quantile(rel,.95),
                          p99=np.quantile(rel,.99),max_relative=rel[j],worst_absolute=absolute[j],worst_target=target[j],
                          max_absolute=absolute.max(),median_target=np.median(target),greater_1pct=int(sum(rel>.01)),greater_5pct=int(sum(rel>.05))))
out=pd.DataFrame(stats)
out.to_csv(DATA/'summary/rms_rounding.csv',index=False)
print(out[out.layer.isin(['E1_r2','E2_pool','E3_r2','all'])].round(7).to_string(index=False))
print(out.query("layer!='all'").nlargest(4,'max_relative')[['tag','layer','greater_5pct','max_relative','worst_absolute','worst_target']].to_string(index=False))
assert len(out)==70