"""End-to-end readback. No model import. Recount raw hits, compare matched photos and direct bootstrap means."""
from photo20 import *
from functools import lru_cache
import datetime
TOP=BASE/'continuation'
SUM=TOP/'summary'
STAGES=['space20','phase20','readout20','content20','kernel20','grid20']
if (SUM/'route21'/'effects_summary.csv').exists():STAGES.append('route21')
ARMS={'route21':46,'space20':30,'phase20':46,'readout20':10,'content20':14,'kernel20':40,'grid20':24}
def cross(x,labels,scope):
    an,bn=labels
    return float(x[an][scope].mean()-x[bn][scope].mean())
def armchecks(stage):
    # Build the directions independently of the analysis code.
    cases=[('geom_all.net_D1' if stage=='space20' else stage+'_D1.net','h_orig','z_orig',False)]
    if stage=='space20':
        cases+=[('geom_oriented.net_D1','h_orig','z_orig',True),
                ('rescue_D1.rescue_local','h_local','h_orig',True),('reverse_D1.reverse_local','z_local','z_orig',True),
                ('rescue_D1.rescue_inner_minus_outer','h_inner','h_outer',True),
                ('reverse_D1.reverse_inner_minus_outer','z_inner','z_outer',True),
                ('rescue_D1.rescue_tan_minus_normal','h_tan','h_normal',True)]
    elif stage=='phase20':
        cases+=[('phase20_D1.hgain_pool','h_pool','h_orig',False),('phase20_D1.zgain_pool','z_pool','z_orig',False),
                ('phase20_D1.hgain_tie','h_tie','h_orig',False),('phase20_D1.hgain_Pavg','h_Pavg','h_orig',False),
                ('phase20_D1.zgain_tie','z_tie','z_orig',False),('phase20_D1.zgain_Pavg','z_Pavg','z_orig',False),
                ('phase20_site_D1.hgain_s16_avg','h_s16_avg','h_orig',True)]
    elif stage=='readout20':
        cases+=[('readout20_D1.hgain_direct','h_direct','h_orig',False),('readout20_D1.zgain_direct','z_direct','z_orig',False),
                ('readout20_D1.net_direct','h_direct','z_direct',False),
                ('readout20_D1.net_exact','h_exact','z_exact',False),('readout20_D1.net_max','h_max','z_max',False)]
    elif stage=='content20':
        cases+=[('content20_site_D1.hgain_real','h_real','h_orig',True),('content20_site_D1.zgain_real','z_real','z_orig',True),
                ('content20_site_D1.h_position','h_real','h_shift',True),
                ('content20_site_D1.z_position','z_real','z_shift',True),('content20_site_D1.h_channels','h_real','h_perm',True),
                ('content20_site_D1.z_channels','z_real','z_perm',True)]
    elif stage=='route21':
        for p in 'hz':
            key='route21_D1.'+p+'_'
            a=p+'_change_'
            b=p+'_sham_'
            start=p+'_orig'
            cases.extend([(key+'raw_full',a+'7',start,False),(key+'adj_full',a+'7',b+'7',False),
                          (key+'raw_solo3',a+'2',start,False),(key+'raw_last3',a+'7',a+'5',False),
                          (key+'raw_without3',a+'5',start,False),(key+'adj_solo3',a+'2',b+'2',False)])
            other='shrink' if p=='h' else 'expand'
            cases.extend([(key+other+'_raw',p+'_other_change',start,False),
                          (key+other+'_adj',p+'_other_change',p+'_other_sham',False)])
            for suffix,op in [('E','Eonly'),('G','Gonly'),('localE','localE')]:
                cases.extend([('route21_site_D1.'+p+'_raw_'+op,a+suffix,start,True),
                              ('route21_site_D1.'+p+'_adj_'+op,a+suffix,b+suffix,True)])
    elif stage=='kernel20':
        cases+=[('kernel20_D1.h_zero','h_zero','h_orig',False),('kernel20_D1.z_zero','z_zero','z_orig',False),
                ('kernel20_D1.h_early_vs_opp','h_change_early','h_opposite_early',False),
                ('kernel20_D1.z_early_vs_opp','z_opposite_early','z_change_early',False)]
        for part in ('all','early','E3','deep','E3skip','E3b'):
            cases.extend([('kernel20_D1.h_'+part+'_raw','h_change_'+part,'h_orig',False),
                          ('kernel20_D1.z_'+part+'_raw','z_orig','z_change_'+part,False),
                          ('kernel20_D1.h_'+part+'_vs_sham','h_change_'+part,'h_sham_'+part,False),
                          ('kernel20_D1.z_'+part+'_vs_sham','z_sham_'+part,'z_change_'+part,False)])
    elif stage=='grid20':
        cases+=[('grid20_D1.g_net','G222','G333',False),('grid20_D1.sep_net','sep2','sep3',False),
          ('grid20_D1.h_conv','G323','G222',False),('grid20_D1.z_conv','G333','G232',False),
          ('grid20_D1.h_hop','G232','G222',False),('grid20_D1.z_hop','G333','G323',False),
          ('grid20_D1.h_enc','G322','G222',False),('grid20_D1.z_enc','G333','G233',False),
          ('grid20_D1.h_dec','G223','G222',False),('grid20_D1.z_dec','G333','G332',False),
          ('grid20_D1.h_swap','swap2_skip','G222',False),('grid20_D1.z_swap','G333','swap3_skip',False)]
    return cases
@lru_cache(maxsize=4)
def idx(n):
    return np.random.default_rng(20261217+n).integers(0,n,(20000,n))
def independent_check(stage):
    coded=frame20(SUM/'selected'/(stage+'.csv')).set_index(['code','weight','domain'])
    assert coded.index.is_unique
    checks=armchecks(stage)
    reviews=[];raw=[];uids0=None
    for tag in TAGS20:
        path=BASE/f'BC20_{stage}_{tag}.zip'
        src=TOP/'checkpoints'/stage/tag
        table=frame20(TOP/'evidence'/f'{stage}_{tag}.csv').set_index(['uid','arm'])
        assert table.index.is_unique
        n=picks=nphotos=pairs=compares=0
        with zipfile.ZipFile(path) as z:
            check20(z)
            for fn in sorted(src.iterdir()):
                if fn.suffix not in ('.json','.npz'):continue
                assert z.read(fn.relative_to(TOP).as_posix())==fn.read_bytes()
            uids={f.stem for f in src.glob('*.json')}
            assert len(uids)==(115 if stage=='content20' else 121) and len(z.namelist())==1+2*len(uids)
            if uids0 is None:uids0=uids
            assert uids==uids0
            for uid in sorted(uids):
                un=(src/uid).relative_to(TOP).as_posix()
                info=json.loads(z.read(un+'.json'))['rows']
                d={g['arm']:g for g in info}
                dom=info[0]['domain']
                with np.load(io.BytesIO(z.read(un+'.npz')),allow_pickle=False) as a:
                    p=a['pick']
                    names=a['arms'].tolist()
                    scores=a['targets'].astype(np.float64)
                    if stage=='space20':
                        np.testing.assert_array_equal(a['line'][:,:,16],scores[[names.index(a0) for a0 in a['profiles'].tolist()],0][:,p])
                assert scores.shape[0]==len(names)==len(d)==len(info)==(2 if stage=='space20' and not len(p) else ARMS[stage])
                assert len(p)==len(set(p.tolist())) and len(p)==d['h_orig']['sites']
                assert set(d)==set(names) and np.isfinite(scores).all()
                assert np.all(np.diff(scores,axis=1)>=0.)
                assert np.all((scores>=0)&(scores<=1))
                if stage!='space20':
                    q=TOP/'checkpoints'/'space20'/tag/(uid+'.npz')
                    with np.load(q,allow_pickle=False) as old:
                        k0=old['arms'].tolist()
                        np.testing.assert_array_equal(old['pick'],p)
                        xx=old['targets']
                        for arm in set(names)&set(k0):
                            np.testing.assert_array_equal(scores[names.index(arm)],xx[k0.index(arm),:2])
                else:
                    q=TOP/'checkpoints'/'space20'/tag/(uid+'.npz')
                sc=table.loc[uid].loc[names]
                np.testing.assert_allclose(sc.cut,[d[k]['cut'] for k in names],atol=1e-12,rtol=0)
                assert np.all(sc.used_fp*1000<=15*sc.ring)
                H=scores>sc.cut.to_numpy()[:,None,None]
                for j in range(H.shape[1]):
                    np.testing.assert_allclose(H[:,j].mean(1),sc['D'+str(j)].to_numpy(),atol=1.e-10,rtol=0)
                    if len(p):np.testing.assert_allclose(H[:,j][:,p].mean(1),sc['site_D'+str(j)].to_numpy(),atol=1.e-10,rtol=0)
                hits=dict(zip(names,H[:,1]))
                for code,a,b,site in checks:
                    if site and not len(p):continue
                    delta=cross(hits,[a,b],p if site else slice(None))
                    raw.append(dict(tag=tag,domain=dom,uid=uid,code=code,value=delta*100))
                n+=scores.shape[2]
                picks+=len(p)
                nphotos+=int(len(p)>0)
                pairs+=len(d);compares+=len(d)*scores.shape[2]
            assert len(table)==pairs and n==(4891 if stage=='content20' else 4909) and picks==806 and nphotos==115
        reviews.append(dict(stage=stage,tag=tag,images=len(uids),oriented_photos=nphotos,arms_per_photo=ARMS[stage],rows=pairs,
                           near=n,oriented=picks,point_arm_comparisons=compares,archive=path.name,sha256=sha(path.read_bytes())))
    c=pd.DataFrame(raw)
    err=0.;comparisons=0
    for group,tags in [('avg5',TAGS20),('first2',FIRST),('check3',CHECK)]:
        tt=c[c.tag.isin(tags)]
        for (code,dom),w in tt.groupby(['code','domain']):
            expected=coded.loc[(code,group,dom),:]
            g=w.groupby('uid')['value'].mean()
            assert len(g)==expected.images==expected.total and len(g)*len(tags)==len(w)
            x=g.to_numpy()
            lo,hi=np.quantile(x[idx(len(g))].mean(1),[.025,.975])
            error=max(abs(expected['mean']-np.mean(x)),abs(lo-expected.lo),abs(hi-expected.hi))
            assert error<1.e-8,(stage,code,group,dom,error)
            err=max(err,float(error));comparisons+=1
    print('verified',stage,'photo/arm rows',sum(v['rows'] for v in reviews),'D1 comparisons',sum(v['point_arm_comparisons'] for v in reviews),'intervals',comparisons,'worst',err,flush=True)
    return dict(stage=stage,files=reviews,intervals=int(comparisons),max_abs_error=err)
def main(stages):
    results=[independent_check(k) for k in stages]
    data=dict(summary_checks=sum(r['intervals'] for r in results),results=results,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               photo_conditions=sum(f['rows'] for r in results for f in r['files']),
               paired_scores=sum(f['point_arm_comparisons'] for r in results for f in r['files']))
    name='audit20' if len(stages)==len(STAGES) else 'audit20_'+'_'.join(stages)
    (SUM/(name+'.json')).write_text(json.dumps(data,indent=2))
    print('PASS',name,data['photo_conditions'],data['paired_scores'],data['summary_checks'])
if __name__=='__main__':main(sys.argv[1:] or STAGES)
