"""BC19 cache follow-up. No model dependencies. Run on a private Colab session."""
from photo20 import *
import platform,scipy
HOME=BASE/'point20'
HOME.mkdir(exist_ok=True)
expected={'residual':'c89ec2ecf91206231f15d4452227a57770e165dc2578926e57458f7f0e71340c',
          'confirm19':'efd35bb9438fd83f05b90b085aeac9f7af9c897b245d462f28e5c8e540bca7d9',
          'scales':'9be416d6edd74c02fb66f5b3d5849afb9d59279ab1b095274a5f09e7bdb796ee'}
def pieces(stage):
    f=BASE/f'BC19_{stage}.zip'
    if not f.exists():f=BASE.parent/'BC19'/'received'/f.name
    assert sha(f.read_bytes())==expected[stage]
    total=0
    tags={'residual':FIRST,'confirm19':CHECK,'scales':TAGS20}[stage]
    with zipfile.ZipFile(f) as z:
        check20(z)
        for name in sorted(p for p in z.namelist() if p.endswith('.json')):
            _,st,tag,fn=name.split('/')
            assert st==stage and tag in tags
            uid=fn[:-5];row=json.loads(z.read(name));r=row['rows']
            dom=r[0]['domain']
            d={a['arm']:a for a in r}
            with np.load(io.BytesIO(z.read(name[:-5]+'.npz')),allow_pickle=False) as ab:
                names=ab['arms'].tolist();pick=ab['pick'].copy();x=ab['targets'].astype('float64')
            assert set(d)==set(names) and len(r)==len(d)==x.shape[0]==(3 if stage=='scales' else 16)
            assert np.isfinite(x).all() and np.all(x[:,0]<=x[:,1]) and np.all((x>=0)&(x<=1))
            assert len(pick)==len(set(pick.tolist())) and (pick>=0).all() and (pick<x.shape[-1]).all()
            cut={}
            for k,b in enumerate(names):
                e=d[b];cut[b]=e['cut']
                assert e['tag']==tag and e['uid']==uid and e['domain']==dom and e['sites']==len(pick) and e['n']==x.shape[-1]
                assert e['used_fp']*1000<=e['ring']*15
                for j in range(2):
                    hit=x[k,j]>cut[b]
                    assert e['D'+str(j)]==hit.mean()
                    if len(pick):assert e['site_D'+str(j)]==hit[pick].mean()
            total+=1
            yield (tag,uid,dom),pick,dict(zip(names,x)),cut
    assert total==(121 if stage=='scales' else 115)*len(tags)
    print('verified',stage,total,flush=True)
def examine(a,pick,x,cut,scope,met,matched):
    tag,uid,dom=a
    idx=pick if scope=='oriented' else np.arange(len(x['z_orig'][0]))
    v={k:b[met,idx] for k,b in x.items()}
    p={k:b>cut[k] for k,b in v.items()}
    z,h=p['z_orig'],p['h_orig']
    L=z&~h;M=~z&~h;S=z&h;N=~z&h
    margin=log20(v['h_orig'])-log20(cut['h_orig'])
    keys=dict(tag=tag,uid=uid,domain=dom,scope=scope,endpoint='D'+str(met))
    r=dict(**keys,n=len(idx),n_L=L.sum(),n_M=M.sum(),n_S=S.sum(),n_N=N.sum(),
           z=z.mean(),h=h.mean(),h_minus_z=h.mean()-z.mean(),lost=L.mean(),miss=M.mean(),stable=S.mean(),new=N.mean())
    assert abs(r['h_minus_z']+r['lost']-r['new'])<1.e-10
    arms=['e','g','aligned','shifted','all','dc','space']
    for arm in arms:
        hh=p['h_'+arm];zz=p['z_'+arm]
        q=paired20(z,h,hh,zz)
        f=v['h_'+arm]>cut['h_orig']
        c=v['h_orig']>cut['h_'+arm]
        q.update(fixed_rel_l=mm20(f[L]),fixed_rel_m=mm20(f[M]),
                 h_score_part=.5*((f.mean()-h.mean())+(hh.mean()-c.mean())),
                 h_cut_part=.5*((c.mean()-h.mean())+(hh.mean()-f.mean())))
        r.update({arm+'_'+k:u for k,u in q.items()})
        r[arm+'_num_saved']=sum(L&hh)
        r[arm+'_num_back']=sum(L&~zz)
        r[arm+'_num_both']=sum(L&hh&~zz)
    for k in list(r):
        if k.startswith('aligned_') and 'num_' not in k:r['specific_'+k[8:]]=r[k]-r[k.replace('aligned','shifted')]
    for cal in [.25,.10,.50]:
        li,mi=match20(L,M,margin,cal)
        assert np.all(np.abs(margin[li]-margin[mi])<=cal+1.e-9)
        m=dict(**keys,cal=cal,n_L=sum(L),n_pairs=len(li),coverage=len(li)/sum(L) if sum(L) else np.nan,
               distance=mm20(abs(margin[li]-margin[mi])),bias=mm20(margin[li]-margin[mi]))
        for arm in arms[:4]:
            hh=p['h_'+arm]
            mod=log20(v['h_'+arm])-log20(v['h_orig'])
            m[arm+'_L']=mm20(hh[li]);m[arm+'_M']=mm20(hh[mi])
            m[arm+'_diff']=m[arm+'_L']-m[arm+'_M']
            m[arm+'_delta']=mm20(mod[li]-mod[mi])
        for tail in ['_L','_M','_diff','_delta']:m['specific'+tail]=m['aligned'+tail]-m['shifted'+tail]
        matched.append(m)
    return r
def main():
    old={};base=[];rows=[];matched=[];idn={};maxerr=0.
    for a,pick,x,c in pieces('scales'):
        assert a not in old
        old[a]=(pick,x,c)
        tag,uid,dom=a
        for sc,ix in [('all',np.arange(x['z'].shape[1])),('oriented',pick)]:
            if not len(ix):continue
            for met in [1,0]:
                b,z,h=[x[k][met,ix]>c[k] for k in ['n','z','h']]
                base.append(dict(tag=tag,uid=uid,domain=dom,endpoint='D'+str(met),scope=sc,n=len(ix),b=b.mean(),z=z.mean(),h=h.mean(),
                                 net=h.mean()-z.mean(),lost=mm20(z&~h),new=mm20(h&~z),stable=mm20(h&z),miss=mm20(~h&~z)))
    for stage in ['residual','confirm19']:
        for a,pick,x,c in pieces(stage):
            assert a not in idn
            idn[a]=len(pick)
            p0,x0,c0=old[a]
            np.testing.assert_array_equal(pick,p0)
            for k in ['z','h']:
                maxerr=max(maxerr,float(abs(x[k+'_orig']-x0[k]).max()),abs(c[k+'_orig']-c0[k]))
            for scope in ['oriented','near115']:
                for met in [1,0]:
                    rows.append(examine(a,pick,x,c,scope,met,matched))
    assert len(idn)==575 and sum(idn.values())==5*806 and len(old)==605
    print('paired cache max absolute baseline difference',maxerr,flush=True)
    audit=dict(archive=expected,photo_weight_pairs=len(idn),site_weight_pairs=sum(idn.values()),all_pairs=len(old),
               maxabs_baseline=maxerr,python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,
               plan_sha256=sha((BASE/'plan.md').read_bytes()),strict_hits=True)
    (HOME/'audit.json').write_text(json.dumps(audit,indent=2))
    log=[]
    for name,data in [('baseline',base),('rescue',rows),('match',matched)]:
        df=pd.DataFrame(data)
        by=['scope','endpoint']+(['cal'] if name=='match' else [])
        save20(df,HOME/(name+'_by_photo.csv'))
        nums=['n','n_L','n_M','n_S','n_N','n_pairs']+[k for k in df if '_num_' in k]
        nums=[k for k in nums if k in df]
        qty=df.groupby(by+['domain','tag'])[nums].sum().reset_index()
        save20(qty,HOME/(name+'_counts.csv'))
        labels=[k for k in df if k not in by+['domain','uid','tag']+nums]
        rr=[k for k in labels if k in ['distance','bias'] or k.endswith('_delta')]
        res=aggregate20(df,by,labels,rr,True)
        save20(res,HOME/(name+'_summary.csv'))
        print(name,len(df),len(res),flush=True)
        main=res[(res.endpoint=='D1')&(res.scope=='oriented')&(res.weight=='avg5')]
        if name=='baseline':
            assert qty[qty.scope=='all'].n.sum()==4909*5*2
            log.append(line20(main,['z','h','net','lost','new','stable','miss']))
        elif name=='rescue':
            log.append(str(qty[(qty.endpoint=='D1')&(qty.scope=='oriented')].groupby('domain')[['n','n_L','n_M','n_S','n_N','e_num_saved','e_num_back','e_num_both']].sum()))
            log.append(line20(main,['e_net','e_harm_z','e_on_l','e_on_m','e_on_hits','e_rel_l','e_rel_m','e_back_l','e_both_l','e_fixed_rel_l','g_rel_l','aligned_rel_l','shifted_rel_l','specific_rel_l','specific_both_l','specific_net','specific_on_l','specific_on_m','specific_on_hits']))
        else:
            log.append(str(qty[(qty.endpoint=='D1')&(qty.scope=='oriented')].groupby(['domain','cal'])[['n_L','n_pairs']].sum()))
            for cal in [.25,.1,.5]:
                log.append(str(cal))
                log.append(line20(main[main.cal.eq(cal)],['coverage','bias','distance','e_L','e_M','e_diff','e_delta','g_diff','aligned_diff','shifted_diff','specific_diff']))
    report='\n'.join(log)
    (BASE/'points20.txt').write_text(report)
    print(report)
    pack20(list(HOME.glob('*'))+[BASE/k for k in ['point.py','photo20.py','plan.md','points20.txt']],BASE,'points')
    print('DONE')
if __name__=='__main__':main()
