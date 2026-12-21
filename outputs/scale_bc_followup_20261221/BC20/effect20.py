"""Photo and target-level comparisons for the phase, grid and kernel tests. CPU only."""
from photo20 import *
import contrasts20 as co
META=BASE/'continuation'
CK=META/'checkpoints'
SIZE={'content20':14,'readout20':10,'phase20':46,'grid20':24,'kernel20':40}
METRICS=['D1','D0','site_D1','site_D0','D1_5','D1_30','auc','fixed_D1','peak_z','tail_z']
def archives(stage,tag):
    folder=CK/stage/tag
    expect=SIZE[stage]
    assert len(list(folder.glob('*.json')))==len(list(folder.glob('*.npz')))==(115 if stage=='content20' else 121)
    for j in sorted(folder.glob('*.json')):
        uid=j.stem
        cache=json.loads(j.read_text())
        rec={a['arm']:a for a in cache['rows']}
        dom=rec['z_orig']['domain']
        assert len(rec)==len(cache['rows'])==expect
        with np.load(j.with_suffix('.npz'),allow_pickle=False) as f:
            names=f['arms'].tolist()
            assert len(names)==len(set(names))==expect and set(names)==set(rec)
            assert all(rec[k]['tag']==tag and rec[k]['uid']==uid and rec[k]['domain']==dom for k in rec)
            pick=f['pick']
            ts=f['targets'].astype(float)
            assert np.isfinite(ts).all() and np.all((ts>=0)&(ts<=1)) and np.all(ts[:,0]<=ts[:,1])
            assert len(pick)==len(set(pick))==rec[names[0]]['sites']
        cut=np.array([rec[k]['cut'] for k in names])
        assert np.isfinite(cut).all() and ts.shape==(expect,2,rec['z_orig']['n'])
        assert all(rec[k]['used_fp']*1000<=rec[k]['ring']*15 for k in names)
        hits=ts>cut[:,None,None]
        for ep in (0,1):
            np.testing.assert_allclose(hits[:,ep].mean(1),[rec[k]['D'+str(ep)] for k in names],atol=1.e-10,rtol=0)
            if len(pick):np.testing.assert_allclose(hits[:,ep][:,pick].mean(1),[rec[k]['site_D'+str(ep)] for k in names],atol=1.e-10,rtol=0)
        # The local unchanged reference must be identical across every independently executed stage.
        sp=CK/'space20'/tag
        baseline={a['arm']:a for a in json.loads((sp/(uid+'.json')).read_text())['rows']}
        with np.load(sp/(uid+'.npz'),allow_pickle=False) as f:
            np.testing.assert_array_equal(pick,f['pick'])
            idx=f['arms'].tolist()
            ss=f['targets']
            refs=['z_orig','h_orig']+(['z_local','h_local','z_e','h_e'] if stage=='content20' else [])
            for nm in refs:
                np.testing.assert_array_equal(ts[names.index(nm)],ss[idx.index(nm),:2])
                for k in ['cut','D1','D0','used_fp','D1_5','D1_30','ring','n']:assert baseline[nm][k]==rec[nm][k],(tag,uid,k)
        yield dict(domain=dom,tag=tag,uid=uid),rec,hits,ts,names,pick
def phase_extra(v,z,h):
    out={}
    lost=z&~h
    for p,b in [('h',h),('z',z)]:
        pool=[b]
        for k in ['P']+['s'+str(j)+'_' for j in co.K]:
            vals=[v[p+'_'+k+str(i)] for i in range(1,4)]
            if k not in ['P','s16_']:pool+=vals
            xx=np.array([b]+vals)
            label=p+'_'+k.rstrip('_')
            out[label+'_any_flip']=mm20(xx.any(0)&~xx.all(0))
            out[label+'_average_flip']=mm20(np.array(vals)!=b[None])
            out[label+'_always']=mm20(xx.all(0))
            out[label+'_miss']=mm20(~xx.any(0))
            out[label+'_lost_any']=mm20(xx[:,lost].any(0) if p=='h' else ~xx[:,lost].all(0))
        xx=np.array(pool)
        out[p+'_pool_flip']=mm20(xx.any(0)&~xx.all(0))
        out[p+'_pool_any_L']=mm20(xx[:,lost].any(0) if p=='h' else ~xx[:,lost].all(0))
        out[p+'_pool_frequency_L']=mm20(xx[1:,lost] if p=='h' else ~xx[1:,lost]) if lost.any() else np.nan
    out['extra_flip']=out['h_pool_flip']-out['z_pool_flip']
    for k in ['P','s1','s4','s8','s16']:out['extra_flip_'+k]=out['h_'+k+'_any_flip']-out['z_'+k+'_any_flip']
    return out
def group_counts(stage,hits,ts,rec,names,pick,obj):
    units=[]
    for scope,ix in [('all',np.arange(hits.shape[2])),('oriented',pick)]:
        if not len(ix):continue
        X=dict(zip(names,hits[:,1][:,ix]));W=dict(zip(names,ts[:,1][:,ix]))
        out=dict(**obj,scope=scope,n=len(ix))
        z=X['z_orig'];h=X['h_orig']
        L=z&~h
        out.update(n_lost=int(L.sum()),lost=mm20(L),new=mm20(h&~z))
        if stage=='phase20':out.update(phase_extra(X,z,h))
        if stage=='grid20':
            a,b=X['G333'],X['G222']
            gl=a&~b;out['n_grid_lost']=int(gl.sum())
            out.update(grid_lost=mm20(gl),grid_new=mm20(b&~a),ordinary_still_lost=mm20(gl[L]),
                       grid_was_lost=mm20(L[gl]),intersection=mm20(gl&L),jaccard=mm20((gl&L)[gl|L]),
                       agree_z=mm20(a==z),agree_h=mm20(b==h))
        for za,ha,zb,hb,key in co.operators(stage):
            a,b,u,v=[X[k] for k in [za,ha,zb,hb]]
            lost=a&~b
            assert len(a)==len(ix)
            change=paired20(a,b,v,u)
            q={k:change[k] for k in ['net','harm_z','on_l','on_m','on_hits','rel_l','rel_m','back_l','both_l']}
            score=W[hb]>rec[ha]['cut'];threshold=W[ha]>rec[hb]['cut']
            q['score']=.5*(mm20(score)-mm20(b)+mm20(v)-mm20(threshold))
            q['cut']=.5*(mm20(threshold)-mm20(b)+mm20(v)-mm20(score))
            assert abs(q['score']+q['cut']-q['net'])<1.e-9
            q['above_margin']=mm20(log20(W[hb])-log20(rec[hb]['cut'])-log20(W[ha])+log20(rec[ha]['cut']))
            if stage=='grid20':
                q['original_lost_delta']=mm20(v[L].astype(float)-b[L].astype(float))
                q['dual_lost_save']=mm20(v[L&lost])
            out.update({key+'_'+k:t for k,t in q.items()})
            out['num_'+key+'_rescued']=int((v&lost).sum())
        if stage=='content20':
            for op in ['shift','perm','both']:
                for key in ['net','harm_z','on_l','on_m','on_hits','rel_l','both_l','score','cut']:
                    out['vs_'+op+'_'+key]=out['real_'+key]-out[op+'_'+key]
        units.append(out)
    return units
def summary(stage,tags):
    out=META/'summary'/stage
    out.mkdir(exist_ok=True,parents=True)
    effect=getattr(co,stage)
    frame=[];points=[]
    for tag in tags:
        for obj,rec,hits,ts,names,pick in archives(stage,tag):
            for metric in METRICS:
                if metric.startswith('site_') and not len(pick):continue
                v={k:r[metric] for k,r in rec.items()}
                assert np.isfinite(list(v.values())).all()
                e=effect(v)
                frame.append(dict(**obj,endpoint=metric,**e))
            points+=group_counts(stage,hits,ts,rec,names,pick,obj)
        print('verified',stage,tag,'including same-device scores',flush=True)
    a=pd.DataFrame(frame);b=pd.DataFrame(points)
    if stage=='content20':assert len(a)==len(tags)*115*len(METRICS) and len(b)==len(tags)*230
    else:assert len(a)==len(tags)*(len(METRICS)*121-12) and len(b)==len(tags)*236
    save20(a,out/'effects_by_photo.csv')
    save20(b,out/'by_point_group.csv')
    save20(b.groupby(['scope','domain','tag'])[[k for k in b if k.startswith(('n_','num_')) or k=='n']].sum().reset_index(),out/'counts.csv')
    labels=[k for k in a if k not in ('uid','domain','tag','endpoint')]
    sets=[]
    for metric,g in a.groupby('endpoint'):
        use=metric in ('D1','site_D1','D0')
        vs=aggregate20(g,['endpoint'],labels,labels if metric in ['peak_z','tail_z'] else (),alltags=use or len(tags)==1)
        sets.append(vs)
    res=pd.concat(sets,ignore_index=True)
    save20(res,out/'effects_summary.csv')
    labels=[k for k in b if not k.startswith(('n_','num_')) and k not in ('uid','domain','scope','tag','n')]
    rr=aggregate20(b,['scope'],labels,raw=[k for k in labels if k.endswith('_margin')],alltags=True)
    save20(rr,out/'point_group_summary.csv')
    top='avg5' if len(tags)==5 else 'first2' if set(tags)==set(FIRST) else tags[0]
    info=[]
    for ep in ['D1','site_D1']:
        sel=res[res.endpoint.eq(ep)&res.weight.eq(top)]
        txt=ep+'\n'+line20(sel,co.SHORT[stage])
        info.append(txt);(BASE/(stage+'_'+ep+'.txt')).write_text(txt)
    if stage=='content20':want=[m+'_'+k for m in co.CONTENTS for k in ['rel_l','both_l','on_l','on_m','on_hits','score','cut']]+['vs_shift_rel_l','vs_perm_rel_l','vs_both_rel_l']
    elif stage=='readout20':want=[m+'_'+k for m in co.READS for k in ['rel_l','on_l','on_m','on_hits','score','cut']]
    elif stage=='phase20':
        want=['h_pool_flip','z_pool_flip','extra_flip','extra_flip_s16','h_s16_any_flip','h_pool_any_L','h_pool_frequency_L','pool_rel_l','pool_on_l','pool_on_m','pool_on_hits','tie_rel_l','Pavg_rel_l','tie_score','tie_cut']
    elif stage=='grid20':
        want=['lost','grid_lost','ordinary_still_lost','grid_was_lost','jaccard','agree_z','agree_h','enc_rel_l','enc_original_lost_delta',
              'hop_rel_l','dec_rel_l','conv_rel_l','conv_original_lost_delta','swap_rel_l','H2_rel_l','tie_rel_l']
    else:
        want=[op+'_'+k for op in ['change_all','sham_all','change_deep','change_E3','sham_E3','change_E3skip'] for k in ['rel_l','on_l','on_m','on_hits']]
    for sub in ['all','oriented']:
        sel=rr[rr.scope.eq(sub)&rr.weight.eq(top)]
        txt=sub+'\n'+line20(sel,want)
        info.append(txt);(BASE/(stage+'_groups_'+sub+'.txt')).write_text(txt)
    (out/'report.txt').write_text('\n'.join(info))
    pack20(list(out.glob('*'))+[BASE/f for f in [stage+'.py','content_notes.md','readout_notes.md','effect20.py','photo20.py','contrasts20.py','plan.md','pitch_notes.md']],BASE,stage+'_summary'+str(len(tags)))
    print('END',stage,tags,len(res),len(rr))
if __name__=='__main__':summary(sys.argv[1],sys.argv[2:] or TAGS20)
