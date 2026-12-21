"""Recheck archived whole-image scores. No new inference and no mixing with L4 predictions."""
from support import *
def main():
    root=ROOT/'recorded219'
    tags=['I27','I28','I29','M27','M28']
    a=pd.concat([csvread(root/'data'/('whole_'+tag+'.csv')) for tag in tags],ignore_index=True)
    a=a[a.arm.isin(['s1','s1.5'])]
    assert len(a)==219*2*5 and not a.duplicated(['uid','tag','arm']).any()
    cohort=read('cohort').set_index('uid')
    expected=pd.concat([csvread(root/'results'/(k+'.csv')) for k in ['panel','whole']])
    checks=[];out=[]
    for ds,t in a.groupby('domain'):
        n=cohort.loc[cohort.domain==ds,'n']
        for metric in ['D1','D0','dice','far_recall','far_D1']:
            v=t.pivot(index='uid',columns=['tag','arm'],values=metric).reindex(n.index)
            if metric in ('D1','D0'):v=v[n>0]
            assert not v.isna().any().any()
            u=v.xs('s1',axis=1,level='arm')[tags]
            w=v.xs('s1.5',axis=1,level='arm')[tags]
            u['avg']=u.mean(axis=1);w['avg']=w.mean(axis=1)
            for tag in tags+['avg']:
                for k in (['all','min5'] if metric=='D1' else ['all']):
                    ok=n.loc[v.index]>=(5 if k=='min5' else 0)
                    y=u.loc[ok,tag];x=w.loc[ok,tag]
                    key='s1.5-s1' if k=='all' and tag!='avg' else k
                    d=expected[(expected.domain==ds)&(expected.tag==tag)&(expected.metric==metric)&(expected.series==key)]
                    assert len(d)==1
                    ref=d.iloc[0]
                    np.testing.assert_allclose([len(x),100*x.mean(),100*y.mean(),100*(x-y).mean()],
                                               [ref.images,ref.left,ref.right,ref['mean']],atol=1e-6,rtol=0)
                    for phase,val in [('n',y),('z',x),('gain',x-y)]:
                        row(out,tag,ds,k+'_'+phase,metric,val)
                    assert out[-1]['pos']==int(ref.pos) and out[-1]['neg']==int(ref.neg)
                    checks.append([ds,tag,metric,k])
    df=pd.DataFrame(out)
    write(df,SUM/'recorded5.csv')
    print(df.query("tag=='avg' and (series=='all_gain' or series=='min5_gain')")[['tag','domain','series','metric','images','mean','lo','hi','pos','tie','neg']].round(4).to_string(index=False))
    save_audit('recorded5',same_photo_means_checked=len(checks),weights=5,unique_images=219,archived=True,new_inference=False)
if __name__=='__main__':main()