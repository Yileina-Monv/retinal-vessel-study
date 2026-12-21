"""Use saved point scores to audit the path results independently of the model, without enumerating permutations."""
from photo20 import *
from collections import Counter
from functools import lru_cache
TOP=BASE/'continuation'
OUT=TOP/'summary'
def unpack(stage,tag,uid):
    f=TOP/'checkpoints'/stage/tag/uid
    d={a['arm']:a for a in json.loads(f.with_suffix('.json').read_text())['rows']}
    with np.load(f.with_suffix('.npz'),allow_pickle=False) as r:
        p=r['pick']
        h={key:scores[1].astype(np.float64)>d[key]['cut'] for key,scores in zip(r['arms'].tolist(),r['targets'])}
    return h,p
@lru_cache(None)
def indices(n):return np.random.default_rng(20261217+n).integers(0,n,size=(20000,n))
def main():
    counts=frame20(OUT/'route21'/'counts_by_photo.csv').set_index(['tag','domain','uid','scope'])
    tab=frame20(OUT/'selected'/'route21.csv').set_index(['code','weight','domain'])
    assert counts.index.is_unique and tab.index.is_unique
    recheck=[];cells=0
    for (tag,dom,uid,scope),r in counts.iterrows():
        H,ids=unpack('route21',tag,uid)
        data=dict(tag=tag,domain=dom,uid=uid,scope=scope)
        if scope=='all':
            ids=np.arange(len(H['z_orig']))
        else:
            prev,idx=unpack('space20',tag,uid)
            np.testing.assert_array_equal(ids,idx)
        assert len(ids)==r['n']
        ct=Counter()
        ct['n']=len(ids)
        for i in ids:
            if H['h_orig'][i] or not H['z_orig'][i]:continue
            ct['lost']+=1
            if scope=='oriented' and prev['h_local'][i]:ct['cross']+=1
            for method,p in [('change','raw_'),('sham','sham_')]:
                def response(k,a='h'):return H[a+'_'+method+'_'+str(k)][i]
                whole,three,rest=response(7),response(2),response(5)
                tests=dict(full_saved=whole,only_saved=three,joint_saved=whole and three,
                           depends3=whole and not rest,both3=three and not response(2,'z'),
                           full_both=whole and not response(7,'z'),E_saved=response('E'),
                           G_saved=response('G'),localE_saved=response('localE'))
                if scope=='oriented':
                    donor=prev['h_local'][i]
                    tests.update(full_cross=whole and donor,only_cross=three and donor,
                                 dep_cross=whole and donor and not rest,E_cross=response('E') and donor,
                                 localE_cross=response('localE') and donor)
                for k,ok in tests.items():ct[p+k]+=int(ok)
        for k,n in r.items():
            if pd.isna(n):assert scope=='all' and 'cross' in k;continue
            assert int(n)==ct[k],(k,tag,dom,uid,scope,n,ct[k])
            cells+=1
            if k not in ('n','lost','cross') and not k.endswith(('_E_saved','_G_saved','_localE_saved')):
                data['route21_'+scope+'.'+k]=100*n/ct['lost'] if ct['lost'] else np.nan
        for side in 'hz':
            def rate(k):return 100.*int(H[side+'_'+k][ids].sum())/len(ids)
            header='route21_'+('D1.' if scope=='all' else 'site_D1.')+side+'_'
            for method,prefix in [('change','raw'),('sham','sham')]:
                m=[rate('orig')]+[rate(method+'_'+str(i)) for i in range(1,8)]
                for bit,name in [(1,'bottleneck'),(2,'three'),(4,'shallow')]:
                    j,k=[b for b in (1,2,4) if b!=bit]
                    # With 0, 1, or 2 other paths already replaced, total marginal weights are one third each.
                    data[header+prefix+'_share_'+name]=(2*(m[bit]-m[0])+m[j+bit]-m[j]+m[k+bit]-m[k]+2*(m[7]-m[7-bit]))/6
                data[header+prefix+'_last3']=m[7]-m[5]
                data[header+prefix+'_full']=m[7]-m[0]
            for suffix in ['share_bottleneck','share_three','share_shallow','last3','full']:
                data[header+'adj_'+suffix]=data[header+'raw_'+suffix]-data[header+'sham_'+suffix]
        for pitch,h,z in [('expand',True,False),('shrink',False,True)]:
            def contrast(op):
                def gain(side,early):
                    key=side+'_'+(op+'_7' if early else 'other_'+op)
                    return (int(H[key][ids].sum())-int(H[side+'_orig'][ids].sum()))*100/len(ids)
                return gain('h',h)-gain('z',z)
            head='route21_'+('D1.' if scope=='all' else 'site_D1.')+'extra_'+pitch+'_'
            data[head+'raw']=contrast('change')
            data[head+'adj']=contrast('change')-contrast('sham')
        recheck.append(data)
    errs=[]
    for (scope,dom),q in pd.DataFrame(recheck).groupby(['scope','domain']):
        w=q.dropna(axis=1,how='all')
        for group,tags in [('avg5',TAGS20),('first2',FIRST),('check3',CHECK),('other_source',['I27','I28','I29'] if dom=='MAPLES' else ['M27','M28'])]:
            f=w[w.tag.isin(tags)].groupby('uid').mean(numeric_only=True)
            for code in f:
                s=tab.loc[(code,group,dom)]
                v=f[code].dropna().to_numpy()
                assert s.images==len(v) and s.total==len(f)
                lo,hi=np.quantile(v[indices(len(v))].mean(1),[.025,.975])
                err=max(abs(s['mean']-v.mean()),abs(s.lo-lo),abs(s.hi-hi))
                assert err<1.e-8,(code,dom,group,err)
                errs.append(err)
    ref=dict(recounted_values=cells,intervals=len(errs),maximum_error=float(max(errs)))
    (OUT/'audit_route_points21.json').write_text(json.dumps(ref,indent=2),encoding='utf8')
    print('PASS pathways, ordinary losses, cross-intervention overlap, symmetric controls and intervals',ref)
if __name__=='__main__':main()
