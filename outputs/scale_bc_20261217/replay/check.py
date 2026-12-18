"""Independent score reconstruction, intervention endpoints and coverage checks. Requires local replay outputs."""
from common import *
from stats import rd,PRIMARY,TAGS,OUT
from decode import split_id
import argparse,pandas as pd
from scipy.stats import rankdata
import re
label=['uid','site']
checked={};missing=[]
def note(key,val):
    assert key not in checked,key
    checked[key]=val
def optional(name):
    if (DATA/(name+'.csv')).is_file():return True
    # Only listed follow-up experiments may be absent. All current evidence is mandatory.
    if name.startswith('bands_e3_') or not name.startswith(('bands_', 'blocks_', 'cuts_', 'trace_green_', 'sensitivity_', 'he_score_', 'lattice_extra_')):
        missing.append(name)
    return False

def near(a,b,tol=2e-7):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=True)
def maximum(a,b):
    assert a.index.equals(b.index) and (a.isna()==b.isna()).all().all()
    return float(np.nanmax(np.abs((a-b).values)))

def sources(meta):
    for tag,(path,h) in CONFIG.items():
        assert sha(path)==h,tag
    note('weights_sha256_matched',list(CONFIG))
    assert len(meta)==279 and set(meta.domain)=={'IDRiD','MAPLES'}
    for ds,part in meta.groupby('domain'):
        count=[int(n) for n in [len(part),(part.ring>0).sum(),(part.n>0).sum(),part.n.sum()]]
        assert count=={'IDRiD':[81,80,74,4498],'MAPLES':[198,122,59,470]}[ds]
        note('all_ring_eligible_points_'+ds,count)
    for row in cohort():
        uid=row['uid']
        a=rgb(uid)
        assert a.shape==(row['H'],row['W'],3) and a.dtype==np.uint8
        key=hashlib.sha256(a.tobytes()).hexdigest()
        assert uid==hashlib.sha256(('scaleBC-v1/'+key).encode()).hexdigest()[:12]
        r=Ref(row)
        assert r.fine.sum()==row['far_n'] and len(r.midpos)==row['mid']
        assert not (r.ring&(~r.scored|r.he)).any()
        assert np.isfinite(r.aff).all() and abs(np.sqrt(np.linalg.det(r.aff[:,:2]))-row['scale_px'])<.000006
    note('unique_rgb_pixel_hashes_verified',len(set(meta.index)))
    cnt=0
    blocked=re.compile(r'(^|_)(train|training|val|validation|dev|development|test|testing|fold|partition|split|source_id|filename|path)($|_)',re.I)
    for folder in [DATA,OUT]:
        for p in folder.glob('*.csv'):
            with p.open(encoding='utf-8-sig') as f:
                head=next(csv.reader(f))
            assert not [k for k in head if blocked.search(k)],p.name
            if 'uid' in head:
                a=pd.read_csv(p,usecols=['uid','domain'],dtype={'uid':str})
                assert a.uid.isin(meta.index).all() and (a.uid.map(meta.domain)==a.domain).all(),p.name
            cnt+=1
    note('tables_checked_for_identifiers_and_partition_columns',cnt)

def replay(tag):
    # Independent construction. Full sort, tie ranks, no threshold/local_scores calls.
    refs=rd('whole_'+tag).set_index(['uid','arm'])
    p=rd('points_'+tag)
    assert len(p)==4968 and not p.duplicated(['uid','x','y']).any()
    tr=rd('transitions').query('tag==@tag').set_index(['uid','metric'])
    assert len(tr)==266
    a=rd('attribution_'+tag)
    near(a.delta,a.target+a['tail'])
    near(a.delta,a.signal3+a.rim3+a.other3)
    near(a.delta,a.exact)
    near(a.rounding,0,1e-10)
    assert len(a)==266
    ct=0
    for row in cohort():
        if not row['n']:continue
        uid=row['uid'];r=Ref(row);g=p[p.uid==uid]
        ys,xs=np.where(r.ring&r.thin)
        np.testing.assert_array_equal(g[['y','x']].to_numpy(),np.c_[ys,xs])
        with np.load(CACHE/'float32'/tag/(uid+'.npz')) as f:
            for arm,n in [('s1','n'),('s1.5','z')]:
                x=f[arm]
                assert x.dtype==np.float32 and x.shape==r.ring.shape
                ref=refs.loc[(uid,arm)]
                neg=np.sort(x[r.ring&~r.v])
                center=x[ys,xs]
                peak=np.maximum.reduce([np.where(r.support[ys+dy,xs+dx],x[ys+dy,xs+dx],0.)
                                    for dx,dy in [(0,0),(0,1),(0,-1),(1,0),(-1,0)]])
                near(center,g['native' if n=='n' else 'zoom'])
                near(peak,g[n+'peak'])
                size=len(center)
                ranks=rankdata(np.r_[center,neg],method='average')
                u=(ranks[:size].sum()-size*(size+1)/2)/(size*len(neg))
                near(u,ref.auc,1e-10)
                for b in [5,15,30]:
                    cut=neg[len(neg)-1-b*int(r.ring.sum())//1000]
                    hits=peak>cut
                    near(hits.mean(),ref['D1' if b==15 else 'D1_'+str(b)],1e-10)
                    if b==15:
                        near(cut,ref.cut,1e-10)
                        near(cut,g['t'+n])
                        assert int(ref.used_fp)==(neg>cut).sum()<=int(r.ring.sum())*15//1000
                        near((center>cut).mean(),ref.D0,1e-10)
                        np.testing.assert_array_equal(hits,g['d'+n])
                        np.testing.assert_array_equal(center>cut,g['d0'+n])
                ct+=1
        for prefix,key in [('d','D1'),('d0','D0')]:
            old=g[prefix+'n'].to_numpy().astype(bool);new=g[prefix+'z'].to_numpy().astype(bool)
            t=tr.loc[(uid,key)]
            assert [t.gain,t.loss,t.stay,t.absent]==[(a&b).sum() for a,b in [(~old,new),(old,~new),(old,new),(~old,~new)]]
    assert ct==266
    note(tag+'_maps_independent_replay',ct)

def probes(meta):
    roster=meta[meta.n>0]
    for tag in PRIMARY+['F0','R1','R2','R3']:
        p=rd('probe_'+tag)
        assert len(p)==133*21*5 and p.layer.nunique()==21
        assert not p.duplicated(['uid','layer','mode','learn']).any()
        assert (p.uid.map(roster.n)==p.n).all()
        near(p.zoom-p.native,p.delta)
        if tag in PRIMARY:
            rr=rd('readout_'+tag)
            assert len(rr)==133*2*2*35 and not rr.duplicated(['uid','layer','mode','arm','grid']).any()
            assert set(rr[(rr.grid=='direct')].layer)==set(p.layer)
            assert (rr.D0<=rr.D1+1e-8).all()
    for ds,v in roster.groupby('domain'):
        buckets=v.groupby(v.index.map(split_id)).size()
        assert set(buckets.index)==set(range(5))
        assert len(roster.index.difference(v.index))>0
        for j in range(5):
            a=v.index.map(split_id)==j
            assert not set(v.index[a])&set(v.index[~a])
        note('probe_new_groups_'+ds,[int(x) for x in buckets])
    e=rd('projection')
    assert len(e)==4*2*7
    near(e.D1,e.previous,1e-10)
    examples=rd('examples')
    aa=rd('points_I27').merge(examples,on=['uid','y','x'],validate='1:1')
    assert len(aa)==4 and (aa.dz-aa.dn==aa.direction).all()
    note('probe_output_and_case_replay',len(e))

def grids(meta,tag):
    fields=['D1','D0','auc','fixed_D1','D1_5','D1_30','cut']
    rows=meta[meta.n>0]
    def paired(kind,n,arm=('native','zoom')):
        g=rd(kind+'_'+tag)
        assert len(g)==len(rows)*n and g.arm.nunique()==n and set(g.uid)==set(rows.index),(kind,len(g),n)
        assert (g.uid.map(rows.n)==g.n).all() and not g.duplicated(['uid','arm']).any()
        assert (g.D0<=g.D1+1e-8).all() and (g.used_fp*1000<=g.ring*15).all()
        return g[g.arm.isin(arm)].assign(scale=lambda d:d.arm.map(dict(zip(arm,['n','z'])))).set_index(
                ['uid','scale'])[fields].sort_index()
    base=paired('layers',12)
    exact=paired('interfaces',40,('n_base','z_base'))
    note(tag+'_d1_batch_drift',float(abs(exact.D1-base.D1).max()))
    density=paired('density',12,('orig384','orig576'))
    checks=[('interfaces',40,('n_base','z_base')),('cuts',64,('native','zoom')),('normalization',12,('n_free','z_free')),
            ('bands',34,('n_base','z_base')),('bands_e3',10,('n_base','z_base'))]
    for name,num,k in checks:
        if optional(name+'_'+tag):
            ref=paired(name,num,k)
            err=maximum(base,ref)
            if name in ('normalization','bands','bands_e3'):
                near(ref,exact,1e-7)
                note(tag+'_'+name+'_vs_interfaces_max',maximum(ref,exact))
            assert err<.1,(tag,name,err)
            note(tag+'_'+name+'_vs_layers_max',err)
    if optional('matched_'+tag):
        both=paired('matched',13)
        near(both,density,1e-7)
        alt=paired('matched',13,('unpacked_native','zoom'))
        err=maximum(both,alt)
        assert err<.1,(tag,err)
        note(tag+'_phase_native_max',err)
    if optional('signal_test_'+tag):
        g=rd('signal_test_'+tag);gg=rd('signal_check_'+tag)
        assert len(g)==127*28 and gg.uid.nunique()==127 and len(gg)==127
        assert gg.sites.sum()==838 and gg[['retained_rgb','retained_std']].max().max()<=1.00001
        src=g[g.edit=='original'].set_index(['uid','scale'])[fields].sort_index()
        err=maximum(src,base.loc[src.index])
        near(src,exact.loc[src.index],1e-7)
        assert err<.1
        note(tag+'_signal_vs_layers_max',err)
        if optional('signal_focus_'+tag):
            f=rd('signal_focus_'+tag)
            assert len(f)==127*16 and set(f.edit)=={0,2,8,10,21,23,29,31} and not f.duplicated(['uid','arm']).any()
            keys=fields+['site_D1','site_D0','site_peak','site_p','unchanged_cut_D1','other_D1']
            for code,edit in [(0,'erase_g'),(31,'original')]:
                a=f[f.edit==code].set_index(['uid','scale'])[keys].sort_index()
                b=g[g.edit==edit].set_index(['uid','scale'])[keys].sort_index()
                near(a,b,1e-6)
            note(tag+'_delivered_endpoints',len(f))
    if optional('blocks_I27'):
        a=rd('blocks_I27')
        assert len(a)==133*42
        choice='III' if tag=='I27' else 'MMM'
        v=a[a.arm.str.endswith(choice)].copy()
        v['scale']=v.arm.str[0]
        v=v.set_index(['uid','scale'])[fields].sort_index()
        err=maximum(base,v)
        assert err<.1
        note(tag+'_weight_endpoints_max',err)

def sites_check(tag):
    a=rd('real_near_'+tag).set_index(label)
    assert len(a)==838 and not a.index.has_duplicates
    ctrl=rd('ctx_'+tag)
    assert len(ctrl)==808
    for key in ['local_shared112','zoom_shared112','trial_same']:near(ctrl[key+'_a'],ctrl[key+'_b'],.001)
    c=rd('contrast_'+tag)
    assert len(c)==838*9*2 and not c.duplicated(label+['arm','scale']).any()
    if optional('pooling_'+tag):
        u=rd('pooling_'+tag).set_index(label+['scale'])
        assert u.shape[0]==838*2 and not u.index.has_duplicates
        for endpoint in ['original','erase_g']:
            r=c[c.arm==endpoint].set_index(label+['scale'])
            near(u[endpoint].sort_index(),r.gap.sort_index(),2e-5)
        nrm=rd('trace_e3_'+tag).query('site_type=="t"').set_index(label+['scale'])
        den=np.array([384. if s=='n' else 576. for s in nrm.index.get_level_values('scale')])
        e=abs(u.rms_E3-nrm.e3norm/den)
        assert e.notna().all() and e.max()<2e-6
        note(tag+'_pool_vs_local_e3_rms_max',float(e.max()))
    if optional('trace_e3_'+tag):
        g=rd('trace_e3_'+tag)
        assert len(g)==838*2*2 and np.isfinite(g.select_dtypes('number')).all().all()
        assert (g.energy1<=g.energy2).all() and g.energy1.min()>=0 and g.energy2.max()<=1.00001
        assert not g.duplicated(label+['site_type','scale']).any()
        norms=g[g.site_type=='t'].set_index(label+['scale'])
        gaps=[]
        for key,part in [('t','target'),('b','background')]:
            d=g[g.site_type==key].set_index(label+['scale'])
            for col,arm in [('z0','erase_g'),('z31','original')]:
                ref=c[c.arm==arm].set_index(label+['scale'])
                assert ref.index.sort_values().equals(d.index.sort_values())
                gaps.extend(abs(d[col]-ref[part]))
        assert max(gaps)<.015,max(gaps)
        note(tag+'_local_green_endpoint_max',float(max(gaps)))
        for k in ['same_l2','same_rms','half_e3']:
            target=norms.e3norm.unstack('scale')
            obs=norms['norm_'+k].unstack('scale')
            if k=='same_rms':
                target['z']/=1.5
                obs['z']/=1.5
            wanted=target*.5 if k=='half_e3' else target.assign(n=target.min(axis=1),z=target.min(axis=1))
            error=float(np.abs(obs/wanted-1).to_numpy().max())
            assert error<.02,(tag,k,error)
            note(tag+'_'+k+'_max_rel_error',error)
    for name in ['globalpaths','paths_near','trace_green']:
        if not optional(name+'_'+tag):continue
        g=rd(name+'_'+tag)
        near(g[['E0','E1','E2','E3','B']].sum(axis=1),g.z31-g.z0,2e-5)
        errs=[]
        for key in ['b','t']:
            u=g[g.site_type==key]
            if name=='trace_green':
                v=u.set_index(label+['scale'])
                assert len(v)==838*2 and not v.index.has_duplicates
                for d,col in [('original','z31'),('erase_g','z0')]:
                    z=c[c.arm==d].set_index(label+['scale'])
                    errs.extend(abs(v[col]-z['target' if key=='t' else 'background']))
            else:
                warps=['widefield'] if name=='globalpaths' else ['width','both']
                for arm in warps:
                    v=(u if name=='globalpaths' else u[u.warp==arm]).set_index(label)
                    assert len(v)==838 and not v.index.has_duplicates
                    for d,col in [('base','z0'),(arm,'z31')]:errs.extend(abs(v[col]-a[key+'_'+d]))
        assert np.isfinite(errs).all() and max(errs)<.07,(name,max(errs))
        note(tag+'_'+name+'_max_logit_drift',float(max(errs)))
    for name,rows in [('stripes',279*56),('measured',279*86),('sensitivity',838*6),('lattice_extra',404*2*26)]:
        if optional(name+'_'+tag):
            d=rd(name+'_'+tag)
            assert len(d)==rows,(name,tag,len(d),rows)
            assert np.isfinite(d.select_dtypes('number')).all().all(),name
            if name=='measured':
                a=d.query('arm=="painted" and width==1.2 and contrast==.12 and scale==1').set_index('uid')
                b=rd('stripes_'+tag).query('arm=="fixed" and width==1.2 and contrast==.12 and scale==1').set_index('uid')
                near(a.loc[b.index,'dz'],b.dz,1e-6)

def panel(meta):
    a=rd('panel')
    assert len(a)==266 and not a.duplicated(['uid','metric']).any()
    z=pd.read_csv(OUT/'panel.csv')
    for k in ('D0','D1'):
        v=a[a.metric==k].set_index('uid')
        for tag in TAGS:
            b=rd('whole_'+tag)
            assert b.uid.nunique()==279 and len(b)==279*(4 if tag in PRIMARY else 2)
            q=b.pivot(index='uid',columns='arm',values=k)
            assert set(q.dropna().index)==set(v.index)
            near(q.loc[v.index,'s1.5']-q.loc[v.index,'s1'],v[tag],1e-10)
        near(v[TAGS].mean(axis=1),v.change,1e-10)
        for ds,g in v.groupby('domain'):
            row=z[(z.domain==ds)&(z.metric==k)&(z.series=='all')].iloc[0]
            near([g.native.mean()*100,g.zoom.mean()*100,g.change.mean()*100],[row.right,row.left,row['mean']],1e-8)
            assert sum(g.change>1e-8)==row.pos and sum(g.change< -1e-8)==row.neg
            note(ds+'_'+k+'_gain_pp',round(float(row['mean']),6))

def additional():
    pairs=rd('location_pairs');n=rd('location_coverage')
    assert len(pairs)==4783 and len(n)==133 and n.paired.sum()==4783
    assert not pairs.duplicated(['uid','x','y']).any() and not pairs.duplicated(['uid','away_x','away_y']).any()
    for k,bound in [('width_bin',0),('ecc',100),('level',.08),('contrast',.05),('occupancy',.10)]:
        assert abs(pairs['diff_'+k]).max()<=bound+1e-7
    src={r['uid']:r for r in cohort()}
    for uid,v in pairs.groupby('uid'):
        ref=Ref(src[uid])
        assert ref.near[v.y,v.x].all() and ref.fine[v.away_y,v.away_x].all()
        d=cv2.distanceTransform((~ref.he).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        assert min(d[v.away_y,v.away_x])>27
    he=rd('he_inventory')
    assert len(he)==133 and he.eligible.min()>0
    for item in he.itertuples():
        row=src[item.uid]
        raw=np.load(CACHE/'native_masks'/(item.uid+'.npy'))
        v,h,valid=np.unpackbits(raw,axis=-1,count=row['W']).view(bool)
        r=Ref(row)
        with np.load(CACHE/'he_edit'/(item.uid+'.npz')) as op:
            y,x=op['xy']
            assert len(y)==item.eligible and (h[y,x]&~v[y,x]&valid[y,x]).all()
            mask=np.zeros((row['H'],row['W']),bool)
            mask[y,x]=True
            q=np.floor(r.coords(r.cross).reshape(-1,2)).astype(int)
            for i,j in [(0,0),(1,0),(0,1),(1,1)]:
                assert not mask[q[:,1]+j,q[:,0]+i].any()
            for k in ['fill','smooth','bright']:assert np.isfinite(op[k]).all()
            w=np.load(CACHE/'he_taper_coef'/(item.uid+'.npy'))
            assert w.shape==y.shape and 0<=w.min()<=w.max()<=1
            mass=np.abs(op['fill'][:,1].astype(float))
            near(np.average(w,weights=mass),.5,1e-6)
    note('no_he_edit_at_vessel_or_target_bilinear_samples',len(he))
    note('matched_points_no_reuse',len(pairs))
    q=rd('he_boundary')
    assert len(q.query('region=="all"'))==133
    note('green_dose_matched_per_photo',len(he))
    for tag in PRIMARY:
        ref=rd('points_'+tag)
        z=pairs.merge(ref[['uid','x','y','dn','dz']],on=['uid','x','y'],validate='1:1')
        assert len(z)==len(pairs)
        np.testing.assert_equal(z[tag+'_near_n_D1'].values,z.dn.values)
        np.testing.assert_equal(z[tag+'_near_z_D1'].values,z.dz.values)
        if optional('he_taper_'+tag):
            d=rd('he_taper_'+tag)
            assert len(d)==266 and set(d.edit)=={'taper'}
            assert d.uid.nunique()==133 and not d.duplicated(['uid','scale']).any()
            assert (d.D0<=d.D1+1e-7).all() and (d.used_fp*1000<=d.ring*15).all()
        for kind,arms in [('he_score',14),('he_brief',6)]:
            if not optional(kind+'_'+tag):continue
            v=rd(kind+'_'+tag)
            assert len(v)==133*arms and v.uid.nunique()==133 and not v.duplicated(['uid','arm']).any()
            a=v[v.edit=='clean'].set_index(['uid','scale'])
            b=rd('layers_'+tag).query('arm in ["native","zoom"]').copy()
            b['scale']=b.arm.map({'native':'n','zoom':'z'})
            keys=['D1','D0','auc','cut']
            err=maximum(a[keys].sort_index(),b.set_index(['uid','scale'])[keys].sort_index())
            assert err<.1
            pure=rd('interfaces_'+tag).query('arm in ["n_base","z_base"]').copy()
            pure['scale']=pure.arm.str[0]
            near(a[keys].sort_index(),pure.set_index(['uid','scale'])[keys].sort_index(),1e-7)
            note(tag+'_'+kind+'_clean_max',err)
    pix=rd('far_pixels')
    assert len(pix)==266*5 and ((pix.plus-pix.minus)==pix.change).all()
    x=pix.pivot(index=['tag','uid'],columns='part',values='change')
    near(x.total,x.drop(columns='total').sum(axis=1))
    note('pixel_partition_verified',len(x))
    # Numerical equivalence to scipy.fft on all five native grid sizes.
    from scipy.fft import dctn,idctn
    from bands import bands
    rng=np.random.default_rng(2042)
    error=[]
    for n in [26,52,104,208,416]:
        m=3*n//2
        a=torch.as_tensor(rng.standard_normal((1,2,n,n),dtype='f'))
        b=torch.as_tensor(rng.standard_normal((1,2,m,m),dtype='f'))
        v=bands(a,b)
        sample=dctn(b.numpy(),norm='ortho',axes=(-2,-1))[...,:n,:n]
        ref=idctn(sample,norm='ortho',axes=(-2,-1))*(n/m)
        error.append(np.abs(v['small'].numpy()-ref).max())
    assert max(error)<1e-5
    note('frequency_projection_max_error_against_scipy',float(max(error)))
    a=rd('fusion')
    assert len(a)==2*133*2*2 and not a.duplicated(['tag','uid','kind','metric']).any()
    near(a.zoom-a.fusion,a.lost_zoom+a.lost_both-a.gained_native-a.gained_neither,1e-10)
    assert set(a.kind)=={'prob','rank'}
    for (tag,k,metric),g in a.groupby(['tag','kind','metric']):
        ref=rd('whole_'+tag).query('n>0').pivot(index='uid',columns='arm',values=metric)
        c=g.set_index('uid').loc[ref.index]
        near(c.zoom,ref['s1.5'],1e-10)
        near(c.native,ref['s1'],1e-10)
        ring=rd('cohort').set_index('uid').loc[c.index,'ring']
        assert (c.fp*1000<=ring*15).all()
    note('fusion_partition_rows',len(a))
    from pooling import held
    # Compare the tied maximizer calculation to explicit exhaustive indexing.
    v=np.random.default_rng(333).integers(0,4,size=(2,3,8,10)).astype('f')
    w=np.random.default_rng(334).integers(0,2,size=v.shape).astype('f')
    def state(q):
        t=torch.as_tensor(q)
        return {'E0':t,'P0':F.max_pool2d(t,2)}
    actual=held(state(v),state(w),0).numpy()
    truth=np.empty_like(actual)
    for a,b,i,j in np.ndindex(truth.shape):
        ix=(a,b,slice(i*2,i*2+2),slice(j*2,j*2+2))
        truth[a,b,i,j]=v[ix][w[ix]==w[ix].max()].mean()
    near(actual,truth,3e-7)
    note('pool_ties_independent_windows',int(actual.size))

    link=rd('case_link')
    assert not link.duplicated(['tag','outcome','uid','initial','subset']).any()
    assert link.pairs.min()>=1
    for (outcome,ds),g in link[(link.initial=='miss')&(link.subset=='all')].groupby(['outcome','domain']):
        assert g.uid.nunique()=={'I27':{'IDRiD':55,'MAPLES':19},'M27':{'IDRiD':51,'MAPLES':14}}[outcome][ds]
    note('case_link_rows',len(link))
    a=rd('stimulus')
    state=rd('green_state')
    assert len(state)==4
    for label,key in [('original','logit31'),('erase_g','logit0')]:
        ref=a[a.arm==label].set_index(['uid','scale']).cpu_center.sort_index()
        near(state.set_index(['uid','scale'])[key].sort_index(),ref,1e-5)
    note('green_state_cases',len(state))
    assert len(a)==8
    for k in ['center','bg']:near(a['cpu_'+k],a['amp_'+k],.01)
    note('color_examples_cpu_cuda_logit_max',float(max(abs(a.cpu_center-a.amp_center).max(),abs(a.cpu_bg-a.amp_bg).max())))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    opt=parser.parse_args()
    meta=rd('cohort').set_index('uid')
    sources(meta);print('inventory',len(meta),flush=True)
    probes(meta);panel(meta)
    print('panels and groups checked',flush=True)
    for tag in PRIMARY:
        replay(tag);print('replayed',tag,flush=True)
        grids(meta,tag)
        sites_check(tag)
    additional()
    if optional('blocks_I28'):assert len(rd('blocks_I28'))==133*16
    if optional('delivery'):
        q=rd('delivery')
        assert len(q)==127*2*5
        near(q[['E1','E3','other']].sum(axis=1),q.intact-q.erased,1e-8)
        p=rd('delivery_points')
        assert len(p)==838*2 and not p.duplicated(['tag','uid','y','x']).any()
        stats=rd('delivery_rescued')
        assert len(stats)==4
        for u in stats.itertuples():
            sub=p[(p.tag==u.tag)&(p.domain==u.domain)]
            g=sub[(sub.n31==0)&(sub.z31==1)]
            assert len(g)==u.gained and len(sub)==u.sites and g.uid.nunique()==u.images
            for i in [0,2,8,10,21,23,29,31]:
                assert getattr(u,'remain_'+str(i))==g['z'+str(i)].sum()
        for tag in PRIMARY:
            view=p[p.tag==tag].groupby('uid').mean(numeric_only=True)
            ref=rd('signal_focus_'+tag).pivot(index='uid',columns='arm',values='site_D1')
            for s in ['n','z']:
                for i in [0,2,8,10,21,23,29,31]:
                    near(view[s+str(i)],ref[s+'_'+str(i)],1e-8)
        note('all_focus_points_replayed',len(p))
    if missing:print('not yet checked:',missing)
    assert opt.partial or not missing,missing
    if not opt.partial:
        (OUT/'verification.json').write_text(json.dumps(checked,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps(checked,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
