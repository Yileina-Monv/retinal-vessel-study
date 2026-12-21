"""Post-hoc accounting along the exact path from E1 output to E3 output.
The four families telescope in log ratios. They are not four ablations.
"""
from support import *
from operands import LAYERS
def run():
    results=[]
    ops=LAYERS[LAYERS.index('E1_r2')+1:LAYERS.index('E3_r2')+1]
    assert len(ops)==14 and ops[0]=='E1_pool' and ops[-1]=='E3_r2'
    fam={'pool':('pool',),'convolution':('c1','c2'),'groupnorm':('gn1','gn2'),'relu':('r1','r2')}
    def ratio(key):
        a=wide[key]
        assert a.min().min()>0
        return np.log(a[1.5]/a[1.])
    for tag in TAGS:
        a=csvread(RAW/f'ops_local_{tag}.csv')
        assert len(a)==806*2 and not a.duplicated(['uid','site','scale']).any()
        for ds,g in a.groupby('domain'):
            wide=g.groupby(['uid','scale']).mean(numeric_only=True).unstack()
            assert len(wide)==(72 if ds=='IDRiD' else 43)
            def add(block,k,val):
                row(results,tag,ds,block,k,val,'log_ratio',1)
            start=ratio('base_E1_r2');end=ratio('base_E3_r2')
            for op in ['rgb']+LAYERS:
                v=ratio(op if op=='rgb' else 'base_'+op)
                add('observed',op,v)
            delta={};prev=start
            for key in ops:
                t=ratio('base_'+key)
                delta[key]=t-prev
                add('step',key,t-prev)
                prev=t
            parts={}
            for name,keys in fam.items():
                parts[name]=sum(d for k,d in delta.items() if k.split('_')[-1] in keys)
                add('E1_to_E3',name,parts[name])
            np.testing.assert_allclose(sum(parts.values()),end-start,atol=1e-11)
            add('E1_to_E3','total',end-start)
            for key in ['E0_r2','E1_r2','E1_pool','E2_r2','E2_pool','E3_r2']:
                after=ratio('trace_'+key)
                add('E3_after_matching',key,after)
                add('E3_change',key,after-end)
            assert abs(ratio('trace_E3_r2')).max()<.01
    df=pd.DataFrame(results)
    write(df,SUM/'step_path.csv')
    out=df[df.series.eq('E1_to_E3')|((df.series=='E3_after_matching') & df.metric.isin(['E1_r2','E2_pool','E3_r2']))].copy()
    out[['mean','lo','hi']]=np.exp(out[['mean','lo','hi']])
    print('geometric factors, null = 1')
    print(out[['domain','tag','series','metric','mean','lo','hi']].round(4).to_string(index=False))
    save_audit('step_path',order=ops,images=115,positions=806,domains=2,models=2,unit='log of per-image ratios',post_hoc=True)
if __name__=='__main__':run()