"""Paired reconstruction and transfer audit from the archived L4 files and the local FP16 replay."""
from photo20 import *
from point import pieces
from collections import Counter
import itertools
ROOT=BASE/'continuation'
DIR=ROOT/'summary'/'cross20'
def local(tag,uid):
    p=ROOT/'checkpoints'/'space20'/tag/(uid+'.json')
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as f:
        x=dict(zip(f['arms'].tolist(),f['targets'][:,:2].astype(float)))
        pick=f['pick']
    info={q['arm']:q for q in json.loads(p.read_text())['rows']}
    return pick,x,{k:d['cut'] for k,d in info.items()}
def main(tags):
    records=[];rows=[];R={}
    for st in ['scales','residual','confirm19']:
        for (tag,uid,domain),p,scores,cuts in pieces(st):
            if tag not in tags:continue
            pick,x,c=local(tag,uid)
            np.testing.assert_array_equal(p,pick)
            keys=['z','h'] if st=='scales' else ['z_e','h_e','z_space','h_space']
            for k in keys:
                a=k+'_orig' if st=='scales' else k
                d=np.abs(scores[k]-x[a])
                ref=scores[k]>cuts[k];obs=x[a]>c[a]
                rec=dict(uid=uid,domain=domain,tag=tag,arm=a,scored=obs.shape[1],sites=len(p),
                         d_max=d.max(),d_sum=d.sum(),cut_shift=c[a]-cuts[k],cut_abs=abs(c[a]-cuts[k]))
                for i in (0,1):
                    rec.update({f'n_diff_D{i}':int((ref[i]!=obs[i]).sum()),f'delta_D{i}':mm20(obs[i])-mm20(ref[i]),
                                f'site_diff_D{i}':int((ref[i,p]!=obs[i,p]).sum()),f'site_delta_D{i}':mm20(obs[i,p])-mm20(ref[i,p])})
                records.append(rec)
            if st=='scales':continue
            for source,v,q in [('L4',scores,cuts),('5080',x,c)]:
                z,h,hh,zz=[v[k][1,p]>q[k] for k in ['z_orig','h_orig','h_e','z_e']]
                a=paired20(z,h,hh,zz)
                m=log20(v['h_orig'][1,p])-log20(q['h_orig'])
                li,mi=match20(z&~h,~z&~h,m,.25)
                a['diff_match']=mm20(hh[li])-mm20(hh[mi])
                a['hminusz']=mm20(h)-mm20(z)
                rows.append(dict(uid=uid,domain=domain,tag=tag,platform=source,n_pairs=len(li),n_L=sum(z&~h),**a))
    ds=pd.DataFrame(records);t=pd.DataFrame(rows)
    assert len(ds)==(121*2+115*4)*len(tags)
    xy=t.pivot(index=['uid','domain','tag'],columns='platform')
    diff=xy.xs('5080',axis=1,level=1)-xy.xs('L4',axis=1,level=1)
    t=pd.concat([t,diff.reset_index().assign(platform='difference')],ignore_index=True)
    assert np.isfinite(ds[['d_max','d_sum','cut_abs']]).all().all()
    metrics=['hminusz','net','harm_z','rel_l','both_l','diff_match','on_l','on_m','on_hits']
    agg=aggregate20(t,['platform'],metrics)
    save20(ds,DIR/'comparisons.csv')
    save20(t,DIR/'repeat_pairs.csv')
    save20(agg,DIR/'repeat_summary.csv')
    s=ds.groupby(['domain','arm']).agg(n=('uid','size'),scored=('scored','sum'),sites=('sites','sum'),
                        err=('d_sum','sum'),mx=('d_max','max'),cut=('cut_abs','max'),
                        diffs=('n_diff_D1','sum'),avg_d1=('delta_D1','mean'),site_diffs=('site_diff_D1','sum'),avg_site=('site_delta_D1','mean')).reset_index()
    s['mae']=s.err/(2*s.scored)
    save20(s,DIR/'cross_platform.csv')
    print(s.round(6).to_string(index=False),flush=True)
    mainkey='avg5' if len(tags)==5 else 'first2' if len(tags)==2 else tags[0]
    text=[]
    for name in ['L4','5080','difference']:
        u=agg[agg.platform.eq(name)&agg.weight.eq(mainkey)]
        text.append(name+'\n'+line20(u,metrics))
    (BASE/'cross20.txt').write_text('\n'.join(text),encoding='utf8')
    save20(t.groupby(['domain','platform'])[['n_pairs','n_L']].sum().reset_index(),DIR/'total_pairs.csv')
    print('max score',ds.d_max.max(),'max cut',ds.cut_abs.max(),'D1 disagreements',ds.n_diff_D1.sum(),'of',ds.scored.sum())
    print('paired baseline differences and matched repeat saved')
if __name__=='__main__':main(sys.argv[1:] or TAGS20)
