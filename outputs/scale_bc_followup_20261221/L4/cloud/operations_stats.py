"""Scale amplification by operation and same-window recovery of detection."""
from support import *
from operands import LAYERS,E3,ORDER
def compute():
    summaries=[];amplitudes=[];count=[];fil=[]
    for tag in TAGS:
        a=csvread(RAW/f'ops_local_{tag}.csv')
        assert set(a.tag)=={tag} and len(a)==806*2 and not a.duplicated(['uid','site','scale']).any()
        assert np.isfinite(a.select_dtypes('number')).all().all()
        r=csvread(RAW/f'ops_ring_{tag}.csv')
        assert set(r.tag)=={tag} and len(r)==115*72 and not r.duplicated(['uid','scale','operation']).any()
        assert set(a.uid)==set(r.uid)
        testscores(r)
        anchor=read('signal_paths_'+tag)
        ctrl=anchor[anchor.edit.isin([0,31])].copy()
        ctrl['operation']=np.where(ctrl.edit==31,'original','erase')
        pairs=r.merge(ctrl,on=['tag','uid','domain','operation','scale'],suffixes=('_new','_green'),validate='1:1')
        assert len(pairs)==115*4
        for col in ['site_D1','site_D0','D1','cut','D0']:
            np.testing.assert_allclose(pairs[col+'_new'],pairs[col+'_green'],atol=1e-8,rtol=0)
        realized=[]
        for name in LAYERS:
            y=a.pivot(index=['uid','site'],columns='scale',values='observed_'+name)
            v=a.pivot(index=['uid','site'],columns='scale',values='base_'+name)
            w=a.pivot(index=['uid','site'],columns='scale',values='factor_'+name)
            assert (w.max(axis=1)==1).all() and (w.min(axis=1)>=0).all()
            np.testing.assert_allclose(v[1]*w[1],v[1.5]*w[1.5],atol=3e-7)
            err=(y[1]-y[1.5]).abs()/v.min(axis=1).clip(lower=1e-7)
            realized.append(err.to_numpy())
        err=np.concatenate(realized)
        count.append(dict(tag=tag,ops=len(LAYERS),sites=len(a)//2,ring_rows=len(r),endpoint_rows=len(pairs),
                          relative_rms_error_median=np.median(err),relative_rms_error_p95=np.quantile(err,.95),worst_relative_rms_error=err.max()))
        for ds,g in a.groupby('domain'):
            v=g.groupby(['uid','scale']).mean(numeric_only=True).unstack()
            def delta(k):return v[k][1.5]-v[k][1]
            signal=delta('gap')-delta('erased')
            row(summaries,tag,ds,'local_signal','natural',signal,'logit',1)
            for i in range(5):row(summaries,tag,ds,'local_signal','zero_'+str(i),delta('zero_'+str(i))-delta('erased'),'logit',1)
            prior=None;tot=None
            for j,key in enumerate(['rgb']+LAYERS):
                z=v['rgb' if key=='rgb' else 'base_'+key]
                assert (z>0).all().all()
                # Contrast within operation, with log-ratio steps adding exactly along the chain.
                gain=np.log(z[1.5]/z[1])
                change=gain if prior is None else gain-prior
                prior=gain
                tot=change if tot is None else tot+change
                np.testing.assert_allclose(tot,gain,atol=1e-10)
                amplitudes.append(dict(tag=tag,domain=ds,stage=key,order=j,rms_n=z[1].mean(),rms_z=z[1.5].mean(),
                         ratio_means=z[1.5].mean()/z[1].mean(),geom_ratio=np.exp(gain.mean()),
                         geom_step=np.exp(change.mean()),**describe(change)))
                if key=='rgb':continue
                row(summaries,tag,ds,'local_remain',key,delta('gap_'+key)-delta('erased'),'logit',1)
                row(summaries,tag,ds,'local_loss',key,delta('gap')-delta('gap_'+key),'logit',1)
                if j-1<=E3:
                    q=v['trace_'+key]
                    orig=v['base_E3_r2']
                    row(summaries,tag,ds,'E3_RMS_before',key,orig[1.5]-orig[1],'rms',1)
                    row(summaries,tag,ds,'E3_RMS_after',key,q[1.5]-q[1],'rms',1)
                    row(summaries,tag,ds,'E3_RMS_drop',key,(orig[1.5]-orig[1])-(q[1.5]-q[1]),'rms',1)
            for k in ['c1','gn1','r1','c2','gn2','r2','pool']:
                shifts=[]
                for i in range(1,4):
                    key=f'E{i}_'+k
                    j=LAYERS.index(key)
                    curr=v['base_'+key];prev=v['base_'+LAYERS[j-1]]
                    shifts.append(np.log(curr[1.5]/curr[1])-np.log(prev[1.5]/prev[1]))
                row(summaries,tag,ds,'log_amplification_E1_E3',k,sum(shifts),'log_ratio',1)
        for ds,g in r.groupby('domain'):
            for response in ['site_D1','D1','site_D0','site_fixedcut','site_margin']:
                q=g.pivot(index='uid',columns=['scale','operation'],values=response)
                diff=q.z-q.n
                def add(fam,k,w):
                    score=response=='site_margin'
                    row(summaries,tag,ds,response+'_'+fam,k,w,'logit' if score else 'pp',1 if score else 100)
                for k in ['original','erase']:add('gain',k,diff[k])
                add('loss','erase',diff.original-diff.erase)
                for key in LAYERS:
                    add('gain',key,diff[key])
                    add('loss',key,diff.original-diff[key])
                    add('remain',key,diff[key]-diff.erase)
                if response=='site_D1':
                    fil.append(diff.assign(tag=tag,domain=ds).reset_index())
                    for i in [1,2,3]:
                        for k in OPS2:
                            w=f'E{i}_'+k
                            prev=LAYERS[LAYERS.index(w)-1]
                            add('change_in_loss',w,diff[prev]-diff[w])
    write(pd.concat(fil),RAW/'ops_images.csv')
    write(pd.DataFrame(amplitudes),SUM/'amplification.csv')
    combined('operations',[pd.DataFrame(summaries)],['site_D1_loss','D1_loss'],['erase','E1_r2','E2_pool','E3_r2'])
    save_audit('operations',counts=count,matched='minimum per pair, RMS',precision='AMP FP16')
if __name__=='__main__':
    OPS2=['c1','gn1','r1','c2','gn2','r2','pool']
    compute()