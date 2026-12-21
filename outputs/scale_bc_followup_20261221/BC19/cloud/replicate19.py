"""Replication across the three weights excluded from the first E3 exchange experiment."""
from residual19 import build
from bench import *
from summary19 import wide,publish,dump,CATS
def get(tag):
    stage='residual' if tag in TAGS else 'confirm19'
    d=getdata(stage,tag);testscores(d)
    assert d.uid.nunique()==115 and len(d)==115*16 and not d.duplicated(['uid','arm']).any()
    return d
def contrasts(q):
    v={}
    for k,dr,sgn in [('h','rescue',1),('z','suppress',-1)]:
        for name in ['e','g','dc','space','aligned','shifted','all']:
            v[dr+'_'+name]=sgn*(q[k+'_'+name]-q[k+'_orig'])
        v[dr+'_alignment']=v[dr+'_aligned']-v[dr+'_shifted']
    return v
def summarize():
    block=[];paired=[]
    d=pd.concat([get(tag) for tag in ALL],ignore_index=True)
    for key in ['site_D1','site_D0','D1','D0','D1_5','D1_30']:
        v=contrasts(wide(d,key))
        publish(block,'replication',key,v,paired if key=='site_D1' else None)
        x=pd.DataFrame(v).reset_index()
        sel=x[x.tag.isin(ALL[2:])]
        assert (sel.groupby(['domain','uid']).size()==3).all()
        # The comparison of interest is the held-out weights, not a bigger population.
        for dom,g in sel.groupby('domain'):
            avg=g.groupby('uid')[list(v)].mean()
            for m in v:row(block,'avg3',dom,key,m,avg[m])
    dump('replication',block,paired,['site_D1'],['rescue_e','suppress_e','rescue_alignment','suppress_alignment'])
    prior=csvread(SUM/'residual.csv')
    matched=prior.merge(pd.DataFrame(block),on=['domain','tag','metric','series'],suffixes=('_a','_b'),validate='1:1')
    assert len(matched)==2*2*6*16
    for col in ['mean','lo','hi','pos','neg','tie']:np.testing.assert_allclose(matched[col+'_a'],matched[col+'_b'],atol=1e-6)
    save_audit('replication',orig_summary_rows=len(matched),conditions=16,extra_weights=3,photos=115)
def main():
    for tag in ALL[2:]:
        a=execute(tag,'confirm19',build,16,only_oriented=True,store_points=True)
        base=a[a.arm.str.endswith('_orig')].copy();base.arm=base.arm.str[0]
        orig=getdata('scales',tag)
        x=base.merge(orig,on=['uid','domain','arm','tag'],suffixes=('','_ref'),validate='1:1')
        assert len(x)==len(base)==230
        for k in ['D1','D0','cut','site_D1','site_D0','peak_z']:
            np.testing.assert_allclose(x[k],x[k+'_ref'],atol=1e-8,rtol=0)
        audit=getdata('confirm19_quality',tag)
        assert (audit.inverse_checked==1).all()
        np.testing.assert_allclose(audit.dc+audit['shift'],audit.total,rtol=1e-5)
        save_audit('replication_'+tag,matched_rows=len(x),energy_fraction_dc=audit.dc.sum()/audit.total.sum(),
                   average_post_match_error=audit.post_error.sum()/audit.applied.sum(),worst_post_match_error=audit.worst.max())
    summarize()
    print(stamp(),'END REPLICATION',flush=True)
if __name__=='__main__':main()