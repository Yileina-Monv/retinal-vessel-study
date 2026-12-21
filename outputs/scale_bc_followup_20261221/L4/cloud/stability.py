"""Post-hoc checks: path context, grouping, domain coverage, and signed tipping points."""
from support import *
def green():
    early=csvread(ROOT/'reference/results/delivery.csv')
    later=csvread(SUM/'green.csv')
    pattern=[];context=[];thresholds=[]
    for tag in TAGS:
        f=read('signal_paths_'+tag)
        for ds,g in f.groupby('domain'):
            x=early[(early.tag==tag)&(early.domain==ds)&(early.series=='site_D1_delta')].set_index('metric')
            y=later[(later.tag==tag)&(later.domain==ds)&(later.series=='site_D1_delta')].set_index('metric')
            n0=int(x.loc['total','images']);n1=int(y.loc['total','images'])
            p=g.pivot(index='uid',columns=['scale','edit'],values='site_D1')
            d=p.z-p.n
            assert len(d)==n1
            Z=[]
            for k in [0,1,4,5,16,17,20,21]:
                v=d[k+8]-d[k+2]
                Z.append(v/(4*math.comb(3,k.bit_count())))
                row(context,tag,ds,'site_delta_E3_minus_E1',f'context_{k}',v)
            total=sum(Z)
            np.testing.assert_allclose(total.mean()*100,y.loc['E3minusE1','mean'],atol=1e-9)
            for metric in ['intact','erased','E1','E3','E3minusE1','total']:
                if metric=='E3minusE1':
                    val=y.loc['old_E3','mean']-y.loc['old_E1','mean']
                else:val=y.loc[('old_' if metric in ['E1','E3'] else '')+metric,'mean']
                pattern.append(dict(tag=tag,domain=ds,endpoint=metric,prior_images=n0,now_images=n1,prior_grouped=x.loc[metric,'mean'],
                                    same_group_l4=val,five_paths=y.loc[metric,'mean'],change_same_images=y.loc[metric,'mean']-val))
                if n0>n1:
                    thresholds.append(dict(tag=tag,domain=ds,metric=metric,observed=n1,additional_eligible_assumed=n0-n1,
                          absent_mean_for_zero=-n1*y.loc[metric,'mean']/(n0-n1),mean_if_absent_zero=y.loc[metric,'mean']*n1/n0))
            if ds=='IDRiD':
                assert n0==n1==72
            else:assert n0==55 and n1==43
    k=pd.DataFrame(context)
    write(k,SUM/'green_contexts.csv')
    write(pd.DataFrame(pattern),SUM/'green_reference.csv')
    write(pd.DataFrame(thresholds),SUM/'sensitivity_hypothetical.csv')
    for (tag,ds),b in k.groupby(['tag','domain']):
        print(tag,ds,'E3 instead of E1 across 8 fixed-context means',round(b['mean'].min(),3),round(b['mean'].max(),3),'positive',int((b['mean']>0).sum()),'lower>0',int((b.lo>0).sum()))
    print(pd.DataFrame(thresholds).query("metric=='E3minusE1'").round(4).to_string(index=False))
    save_audit('context',comparisons=32,verified_direct_difference=True,exploratory=True)
if __name__=='__main__':green()