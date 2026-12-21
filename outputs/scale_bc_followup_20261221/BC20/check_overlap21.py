"""Recount key overlap and fixed-cut contrasts directly from three sets of ZIP members, one site at a time."""
from photo20 import *
from contextlib import ExitStack
from collections import Counter
from functools import lru_cache
SUM=BASE/'continuation'/'summary'
HERE=SUM/'overlap21'
@lru_cache(None)
def ix(n):return np.random.default_rng(20261217+n).integers(0,n,(20000,n))
def main():
    counts=frame20(HERE/'counts_by_photo.csv').set_index(['tag','domain','uid'])
    out=[]
    assert len(counts)==575 and counts.index.is_unique
    for tag in TAGS20:
        with ExitStack() as stack:
            stages=('content20','phase20','readout20')
            zips={s:stack.enter_context(zipfile.ZipFile(BASE/f'BC20_{s}_{tag}.zip')) for s in stages}
            cases=sorted(Path(k).stem for k in zips['content20'].namelist() if k.endswith('.json'))
            assert len(cases)==115 and len(set(cases))==115
            for uid in cases:
                arms={};cuts={};index=None
                for s,z in zips.items():
                    prefix=f'checkpoints/{s}/{tag}/{uid}'
                    rows=json.loads(z.read(prefix+'.json'))['rows']
                    dom=rows[0]['domain']
                    lookup={m['arm']:m['cut'] for m in rows}
                    with np.load(io.BytesIO(z.read(prefix+'.npz')),allow_pickle=False) as u:
                        sel=u['pick'].tolist()
                        if index is None:index=sel
                        assert index==sel
                        for label,array in zip(u['arms'].tolist(),u['targets']):
                            if label in arms:
                                assert cuts[label]==lookup[label]
                                np.testing.assert_array_equal(arms[label],array)
                            arms[label]=array;cuts[label]=lookup[label]
                c=Counter()
                for i in index:
                    def seen(label):return bool(float(arms[label][1,i])>float(cuts[label]))
                    c['targets']+=1
                    for p in ('h','z'):
                        old,new=p+'_orig',p+'_real'
                        c[p+'fix']+=int(float(arms[new][1,i])>cuts[old])-int(seen(old))
                        c[p+'cur']+=int(seen(new))-int(seen(old))
                    if not seen('z_orig') or seen('h_orig'):continue
                    modes=tuple(seen(a) for a in ('h_direct','h_pool','h_local'))
                    c['dpe_'+''.join(str(int(t)) for t in modes)]+=1
                    subsets=['L']
                    if not any(modes[:2]):
                        subsets.append('R')
                        if seen('z_direct') and seen('z_pool'):subsets.append('T')
                    for label in subsets:
                        c[label]+=1
                        for arm in ('local','real','shift','perm','both'):
                            if seen('h_'+arm):
                                c[label+'_'+arm+'_saved']+=1
                                if not seen('z_'+arm):c[label+'_'+arm+'_both']+=1
                raw=counts.loc[(tag,dom,uid)]
                for k,v in raw.items():assert v==c[k],(tag,dom,uid,k,v,c[k])
                r=dict(uid=uid,domain=dom,tag=tag)
                for k,den,num in [('R_of_L','L','R'),('local_only_of_L','L','dpe_001'),
                                  ('local_only_reverse_of_L','L','R_local_both'),('real_only_of_L','L','R_real_saved'),
                                  ('h_vs_orig_fixed','targets','hfix'),('z_vs_orig_fixed','targets','zfix'),
                                  ('h_vs_orig_rate','targets','hcur'),('z_vs_orig_rate','targets','zcur')]:
                    r['overlap.'+k]=100*c[num]/c[den] if c[den] else np.nan
                for sub in ('L','R','T'):
                    for method in ('local_saved','real_saved','local_both','real_both','over_shift_saved','over_perm_saved'):
                        val=c[sub+'_'+method]
                        if method.startswith('over_'):val=c[sub+'_real_saved']-c[sub+'_'+method[5:]]
                        r['remain_'+sub+'.'+method]=100*val/c[sub] if c[sub] else np.nan
                out.append(r)
    df=pd.DataFrame(out)
    table=frame20(SUM/'selected'/'overlap21.csv').set_index(['code','weight','domain'])
    errs=[]
    for dom,allrows in df.groupby('domain'):
        for name,group in [('avg5',TAGS20),('first2',FIRST),('check3',CHECK),('other_source',['I27','I28','I29'] if dom=='MAPLES' else ['M27','M28'])]:
            v=allrows[allrows.tag.isin(group)].groupby('uid',sort=True).mean(numeric_only=True)
            for metric in v:
                a=v[metric].dropna().to_numpy()
                b=table.loc[(metric,name,dom)]
                assert b.images==len(a) and b.total==len(v)
                ci=np.quantile(a[ix(len(a))].mean(1),[.025,.975])
                error=max(abs(a.mean()-b['mean']),abs(ci[0]-b.lo),abs(ci[1]-b.hi))
                assert error<1.e-8,(metric,dom,name,error)
                errs.append(error)
    stats=dict(photos=int(len(df.uid.unique())),combinations=len(df),sites=int(counts.targets.sum()),
               compared_counts=int(counts.size),intervals=len(errs),maximum_error=max(errs))
    (SUM/'audit_overlap21.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print('PASS scalar overlap readback',stats)
if __name__=='__main__':main()
