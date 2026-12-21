"""Make subset-specific audit and figure labels without weakening numeric replay checks."""
import re

def one(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
def change(name,s):
    if name=='stats.py':
        return one(s,"(74 if ds=='IDRiD' else 59)","(74 if ds=='IDRiD' else 47)")
    if name=='precision.py':
        return one(s,"len(audit),133,","len(audit),121,")
    if name=='spatial.py':return one(s,'[1,50,100,133]','[1,50,100,121]')
    if name=='pooling.py':return one(s,'[1,127]','[1,115]')
    if name=='check.py':
        # New SciPy preserves float32 in rankdata. Sum in double precision as in the PR environment.
        s=one(s,"rankdata(np.r_[center,neg],method='average')","rankdata(np.r_[center,neg].astype(np.float64),method='average')")
        s=one(s,'[198,122,59,470]','[138,91,47,411]')
        # Record counts follow the archive, eligibility from geometry and deterministic site selection.
        # 219 inputs, 121 eligible, 4,909 thin points, 115 oriented cases, 806 oriented sites.
        for before,after in [(279,219),(133,121),(266,242),(4968,4909),(127,115),(838,806),(808,754),(404,377)]:
            s=re.sub(r'\b'+str(before)+r'\b',str(after),s)
        s=one(s,'    assert len(pairs)==4783 and len(n)==121 and n.paired.sum()==4783',"""    assert len(n)==121 and n.uid.is_unique and len(pairs)==n.paired.sum()==4724
    assert pairs.groupby('domain').size().to_dict()=={'IDRiD':4338,'MAPLES':386}
    expected=rd('cohort').query('n>0').set_index('uid').n.sort_index()
    pd.testing.assert_series_equal(n.set_index('uid').n.sort_index(),expected,check_names=False)
    observed=pairs.groupby('uid').size().reindex(expected.index,fill_value=0)
    np.testing.assert_array_equal(observed,n.set_index('uid').paired.loc[expected.index])
    assert (observed<=expected).all()""")
        s=one(s,"        assert g.uid.nunique()=={'I27':{'IDRiD':55,'MAPLES':19},'M27':{'IDRiD':51,'MAPLES':14}}[outcome][ds]","""        points=rd('points_'+outcome)
        a=points[(points.domain==ds)&(points.dn==0)]
        changes=a.groupby('uid').dz.nunique()
        assert set(g.uid)==set(changes[changes==2].index)""")
        s=one(s,"    sources(meta);print('inventory',len(meta),flush=True)","""    note('scope','available219 / IDRiD81 + MAPLES138 / not the full PR26 pool')
    sources(meta);print('inventory',len(meta),flush=True)""")
        s=one(s,"    for tag in PRIMARY+['F0','R1','R2','R3']:","""    sites=rd('sites_near')
    assert len(sites)==806 and sites.uid.nunique()==115 and not sites.duplicated(['uid','site']).any()
    assert sites.groupby('domain').size().to_dict()=={'IDRiD':659,'MAPLES':147}
    assert set(sites.uid)<=set(roster.index)
    for tag in PRIMARY+['F0','R1','R2','R3']:""")
        return s
    if name=='figures.py':
        # Keep the full confidence intervals visible for the 138-image MAPLES subset.
        s=one(s,'ax.set_xlim(-4.5,17)','ax.set_xlim(-4.5,18.5)')
        s=one(s,'ax.set_xticks([-.5,0,.5,1,1.5,2]);ax.set_xlim(-1,2.4)','ax.set_xticks([-.5,0,.5,1,1.5,2,2.5]);ax.set_xlim(-1,2.75)')
        s=one(s,'74 if not j else 59','74 if not j else 47')
        s=one(s,'[81,198][j]','[81,138][j]')
        s=one(s,'较疏    ·    24 张','较疏    ·    21 张')
        s=one(s,'较密    ·    35 张','较密    ·    26 张')
        s=one(s,"['72','55'][j]","['72','43'][j]")
        s=one(s,"['659','179'][j]","['659','147'][j]")
        s=one(s,"['55 / 51','19 / 14'][j]","' / '.join(str(int(sub(data,t,ds,o+'_miss_all').loc['original_score','images'])) for o,t in zip(PRIMARY,PRIMARY[::-1]))")
        s=one(s,"    fig.savefig(PLOT/","    fig.text(.01, -.026, '本地恢复数据  ·  IDRiD 81 张，MAPLES 138 张  ·  仅供研究复核', fontsize=8.5, color=GRAY, ha='left', va='top')\n    fig.savefig(PLOT/")
        return s
    return s
