"""Companion analyses for paired images, masks, context, pitch and injected signals."""
from stats import *
from itertools import permutations

def decompose(m,keys=('encoder','hops','decoder')):
    # Average over all insertion orders, report all single changes and leave-one-reverted.
    parts={k:0 for k in keys}
    def col(mask):
        return m['G'+''.join('2' if k in mask else '3' for k in keys)]
    empty=col([]);full=col(keys)
    for order in permutations(keys):
        seen=[]
        for k in order:
            prev=col(seen)
            seen.append(k)
            parts[k]=parts[k]+(col(seen)-prev)/math.factorial(len(keys))
    np.testing.assert_allclose(sum(parts.values()),full-empty,atol=1e-7)
    v={**parts,'total':full-empty}
    if 'sep3' in m:
        v.update({'separate':m.sep2-m.sep3,'regular':m.zoom-m.native,
          'tied-minus-separate':(full-empty)-(m.sep2-m.sep3),'tied-minus-regular':(full-empty)-(m.zoom-m.native)})
    for key in keys:
        v[key+'_only']=col([key])-empty
        v[key+'_remove']=full-col(set(keys)-{key})
        other=[k for k in keys if k!=key]
        for a,b in product((0,1),repeat=2):
            group=[k for k,p in zip(other,(a,b)) if p]
            v[key+f'_on_{a}{b}']=col(group+[key])-col(group)
    # Pair interactions averaged over the third factor, as a diagnostic of strong coupling.
    for i,k in enumerate(keys):
        for j in keys[i+1:]:
            c=set(keys)-{k,j}
            v[k+'*'+j]=sum(col(s|{k,j})-col(s|{k})-col(s|{j})+col(s) for s in [set(),c])/2
    return v

def pitch():
    z=Results()
    for source in ['lattice','lattice_extra','matched']:
        for tag,df in available(source):
            for ds,g in df.groupby('domain'):
                views={}
                if source=='matched':
                    for k in ['D1','D0','auc','fixed_D1','D1_5','D1_30','center_z','tail_z']:
                        views[k]=g.pivot(index='uid',columns='arm',values=k)
                else:
                    for k in ['z','p']:
                        m=g.groupby(['uid','site_type','arm'])[k].mean().unstack('arm')
                        t=m.xs('t',level='site_type')
                        b=m.xs('b',level='site_type')
                        for f,q in [('target',t),('negative',b),('gap',t-b)]:
                            views[k+'_'+f]=q
                for k,v in views.items():
                    unit='logit' if k.endswith('_z') or k.startswith('z_') else 'pp'
                    s=1 if unit=='logit' else 100
                    z.set(tag,ds,source+'_'+k,unit)
                    for metric,x in decompose(v).items():
                        z.put(metric,x,s)
                    for arm in v:
                        if arm[0] in '23':
                            base='G'+arm[0]*3
                            a,b=(v[arm],v[base]) if arm[0]=='3' else (v[base],v[arm])
                            z.put('shift'+arm,a,s,b)
                        else:z.put('level_'+arm,v[arm],s)
    z.save('pitch')

def context():
    z=Results()
    for tag,df in available('ctx'):
        for ds,g in df.groupby('domain'):
            m=g.groupby(['uid','site_type']).mean(numeric_only=True)
            t=m.xs('t',level='site_type');b=m.xs('b',level='site_type')
            for f,x in [('target',t),('negative',b),('gap',t-b)]:
                z.set(tag,ds,f,'logit')
                def joint(a):return x[a+'_b']-x[a+'_a']
                full=joint('plain')
                for k in ['plain','all','enc','dec','first','equal','eq_all','trial_same']:
                    z.put(k,x[k+'_b'],1,x[k+'_a'])
                z.put('fov_change',full,1,joint('equal'))
                for k in ['all','enc','dec','first','eq_all']:
                    reference=joint('equal') if k=='eq_all' else full
                    z.put('loss_shared_'+k,reference,1,joint(k))
                for r in ['6','16','36','64','112']:
                    outer=(x['mix'+r+'_a']-x.plain_a+x.plain_b-x['mix'+r+'_b'])/2
                    z.put('inside'+r,full-outer)
                    z.put('outside'+r,outer)
                    z.put('outside'+r+'_on_n',x['mix'+r+'_a'],1,x.plain_a)
                    z.put('outside'+r+'_on_z',x.plain_b,1,x['mix'+r+'_b'])
                    if r in ['16','112']:
                        fix=(joint('local_shared'+r)-joint('zoom_shared'+r))/2
                        z.put('outside'+r+'_fixed',fix)
                        z.put('outside'+r+'_loss',outer,1,fix)
    z.save('context')

def stripe():
    z=Results()
    for tag,df in available('stripes'):
        for (ds,c),g in df[df.contrast>0].groupby(['domain','contrast']):
            for k in ['dz','dmargin','dp']:
                unit='logit' if k!='dp' else 'pp';s=1 if unit=='logit' else 100
                z.set(tag,ds,k+'_'+str(c),unit)
                m=g.pivot(index='uid',columns=['scale','arm','width'],values=k)
                widths=sorted(set(g.width))
                for w in widths:
                    for step in [1,1.5]:
                        y=m[step,'fixed',w]
                        z.put(f'w{w:g}_s{step:g}',y,s)
                    z.put(f'bg_w{w:g}',m[1.5,'fixed',w],s,m[1,'fixed',w])
                for w in (1.2,2.7):
                    f=widths[widths.index(w)+1]
                    ref=m[1,'fixed',w];base=m[1.5,'fixed',w]
                    wide=m[1.5,'fixed',f];both=m[1.5,'both',w]
                    long=m[1.5,'long',w];actual=m[1.5,'actual',w]
                    for name,x,y in [
                        ('actual',actual,ref),('both',both,ref),('interpolation',actual,both),
                        ('background',base,ref),('width',wide,base),('length',long,base),
                        ('pre_width',m[1,'fixed',f],ref),('pre_length',m[1,'long',w],ref),
                        ('preserve_mass',m[1.5,'mass',w],base),
                        ('pre_mass',m[1,'mass',w],ref),('width_g_long',both,long),
                        ('width_minus_length',wide,long)]:
                        z.put(f'{name}_{w:g}',x,s,y)
                    # Symmetric allocation around the enlarged background; raw simulation retains interpolation.
                    z.put(f'width_avg_{w:g}',.5*(wide-base+both-long),s)
                    z.put(f'length_avg_{w:g}',.5*(long-base+both-wide),s)
                if c==.26:
                    z.put('bright',m[1,'bright',1.2],s)
                    z.put('dark-bright',m[1,'fixed',1.2],s,m[1,'bright',1.2])
    z.save('stripe')

def regions(m,ds,meta):
    yield 'all',m
    if ds=='MAPLES':
        high=meta.loc[m.index,'scale_px']>1.3
        yield 'sparse',m[~high]
        yield 'dense',m[high]

def density():
    z=Results()
    meta=rd('cohort').set_index('uid')
    for tag,df in available('density'):
        for ds,g in df.groupby('domain'):
            for k in ['D1','D0','auc','fixed_D1','center_z','tail_z']:
                unit='logit' if k.endswith('_z') else 'pp';s=1 if unit=='logit' else 100
                view=g.pivot(index='uid',columns='arm',values=k)
                for group,m in regions(view,ds,meta):
                    z.set(tag,ds,k+'_'+group,unit)
                    for arm in m:z.put('level_'+arm,m[arm],s)
                    for a,b in [('orig576','orig384'),('orig864','orig576'),('orig864','orig384'),
                                ('low384','low256'),('low576','low384'),('low864','low576'),
                                ('orig384','low384'),('orig576','low576'),('orig864','low864'),
                                ('low576','low576_via384'),('orig576_center','orig384'),('orig864_center','orig576_center')]:
                        z.put(a+'-'+b,m[a],s,m[b])
                    z.put('second-first',m.orig864-m.orig576,s,m.orig576-m.orig384)
                    z.put('effect_of_detail',m.orig576-m.orig384,s,m.low576-m.low384)
    z.save('density')

def density_interaction():
    # Case-wise pairing survives the two models and all views. Compare disjoint density strata.
    meta=rd('cohort').set_index('uid')
    sets=list(available('density',PRIMARY))
    if len(sets)!=2:return
    z=Results()
    for k in ['D1','D0','auc']:
        avg={t:d[d.domain=='MAPLES'].pivot(index='uid',columns='arm',values=k) for t,d in sets}
        avg['mean']=(avg['I27']+avg['M27'])/2
        for tag,v in avg.items():
            for group in ['all','min5']:
                keep=meta.loc[v.index,'n']>=(5 if group=='min5' else 1)
                im=v[keep];sparse=meta.loc[im.index,'scale_px']<=1.3
                for src in ['orig','low']:
                    a=im[src+'384'];b=im[src+'576'];c=im[src+'864']
                    for metric,d in [('first',b-a),('second',c-b),('net',c-a),('bend',c-2*b+a)]:
                        h=k+'_'+src+'_'+group
                        x=d[sparse];y=d[~sparse]
                        for which,r in [('sparse',x),('dense',y)]:
                            z.set(tag,'MAPLES',h+'_'+which)
                            z.put(metric,r,100)
                        rng=np.random.default_rng(157)
                        v1=rng.choice(x,(20000,len(x))).mean(1)
                        v2=rng.choice(y,(20000,len(y))).mean(1)
                        l,u=np.quantile((v1-v2)*100,[.025,.975])
                        z.set(tag,'MAPLES',h+'_diff')
                        z.rows.append(dict(**z.pre,metric=metric,images=len(d),left=x.mean()*100,right=y.mean()*100,
                                        mean=(x.mean()-y.mean())*100,lo=l,hi=u))
    z.save('density_interaction')

def transfer():
    meta=rd('cohort').set_index('uid')
    z=Results()
    tables={t:g.pivot(index='uid',columns='arm') for t,g in available('whole')}
    if not tables:return
    for ds in DM:
        idx=meta.index[(meta.domain==ds)&(meta.n>0)]
        for metric in ['D1','D0','auc','fixed_D1','mid_D1','far_D1','far_recall','fixed_fp']:
            pp=(metric!='fixed_fp')
            view=pd.DataFrame({t:f[metric]['s1.5']-f[metric]['s1'] for t,f in tables.items()}).loc[idx]
            if set(TAGS)<=set(tables):
                view['Iavg']=view[['I27','I28','I29']].mean(axis=1)
                view['Mavg']=view[['M27','M28']].mean(axis=1)
                view['avg']=view[TAGS].mean(axis=1)
            for group,m in regions(view,ds,meta):
                for tag in m:
                    z.set(tag,ds,group,'pp' if pp else 'per1000')
                    z.put(metric,m[tag],100 if pp else 1)
                for a,b in [('I27','M27'),('Iavg','Mavg')]:
                    if a in m and b in m:
                        z.set(a+'-'+b,ds,group,'pp' if pp else 'per1000')
                        z.put(metric,m[a],100 if pp else 1,m[b])
            if ds=='MAPLES':
                _,sparse,dense=list(regions(view,ds,meta))
                for tag in view:
                    x=sparse[1][tag].dropna().to_numpy();y=dense[1][tag].dropna().to_numpy()
                    s=100 if pp else 1
                    # Independent images in the density strata. Paired exposures remain together.
                    rng=np.random.default_rng(827)
                    vals=(rng.choice(x,(20000,len(x))).mean(1)-rng.choice(y,(20000,len(y))).mean(1))*s
                    l,h=np.percentile(vals,[2.5,97.5])
                    z.set(tag,ds,'sparse-dense','pp' if pp else 'per1000')
                    z.rows.append(dict(**z.pre,metric=metric,images=len(x)+len(y),left=x.mean()*s,right=y.mean()*s,
                                       mean=(x.mean()-y.mean())*s,lo=l,hi=h))
    z.save('transfer')
def blocks():
    z=Results()
    for tag,df in available('blocks'):
        for ds,g in df.groupby('domain'):
            for k in ['D1','D0','auc','fixed_D1','center_z','tail_z']:
                unit='logit' if k.endswith('_z') else 'pp';s=1 if unit=='logit' else 100
                view=g.pivot(index='uid',columns='arm',values=k)
                native=view.filter(regex='^n_').rename(columns=lambda c:c[2:])
                zoom=view.filter(regex='^z_').rename(columns=lambda c:c[2:])
                z.set(tag,ds,k+'_gain',unit)
                for key in native:z.put(key,zoom[key],s,native[key])
                for p,q in [('F','I'),('F','M'),('I','M')]:
                    if p*3 not in native:continue
                    for label,m in [('delta',zoom-native),('orig',native),('zoom',zoom)]:
                        sub=pd.DataFrame({'G'+key.replace(p,'3').replace(q,'2'):m[key]
                                          for key in m if set(key)<={p,q}})
                        assert sub.shape[1]==8
                        z.set(tag,ds,k+'_'+label+'_'+q+'-'+p,unit)
                        for name,x in decompose(sub,('early','deep','decoder')).items():
                            z.put(name,x,s)
    z.save('blocks')

def readout():
    z=Results()
    for tag,df in available('readout'):
        for (ds,scheme,grid),g in df.groupby(['domain','mode','grid']):
            for k in ['D1','D0','auc','D1_5','D1_30','pAUC3']:
                z.set(tag,ds,'_'.join([scheme,grid,k]))
                m=g.pivot(index='uid',columns=['layer','arm'],values=k)
                for layer in g.layer.unique():
                    v=m[layer]
                    z.put(layer,v.zoom,100,v.native)
    z.save('readout')

def contrast():
    z=Results()
    for tag,df in available('contrast'):
        for ds,g in df.groupby('domain'):
            for k in ['target','background','gap','pt','pb','p_gap']:
                unit='logit' if k in ['target','background','gap'] else 'pp';s=1 if unit=='logit' else 100
                m=g.groupby(['uid','arm','scale'])[k].mean().unstack(['arm','scale'])
                z.set(tag,ds,k,unit)
                effect=lambda a:m[a]['z']-m[a]['n']
                for arm in g.arm.unique():
                    z.put(arm,m[arm]['z'],s,m[arm]['n'])
                    if arm=='original':continue
                    z.put('loss_'+arm,effect('original'),s,effect(arm))
                    for step in ('n','z'):z.put('signal_'+step+'_'+arm,m['original'][step],s,m[arm][step])
                for control in ('offsite','rotated','blur'):
                    z.put('control_'+control,effect(control),s,effect('erase'))
                for a,b in [('g','rb'),('rb','g')]:
                    term=.5*(effect('original')-effect('erase_'+a)+effect('erase_'+b)-effect('erase'))
                    z.put('allocation_'+a,term,s)
    z.save('contrast')

def interfaces():
    z=Results()
    for tag,df in available('interfaces'):
        for ds,g in df.groupby('domain'):
            for k in ['D1','D0','auc','D1_5','D1_30','center_z','tail_z','fixed_D1']:
                unit='logit' if k.endswith('_z') else 'pp';s=1 if unit=='logit' else 100
                v=g.pivot(index='uid',columns='arm',values=k)
                z.set(tag,ds,k,unit)
                z.put('gain',v.z_base,s,v.n_base)
                for j in ['E0','E1','E2','E3','B','E13','all']:
                    n,o=v['n_other_'+j],v['z_other_'+j]
                    sn,sz=v['n_self_'+j],v['z_self_'+j]
                    z.put('send_to_n_'+j,n,s,v.n_base)
                    z.put('loss_at_z_'+j,v.z_base,s,o)
                    z.put('roundtrip_n_'+j,sn,s,v.n_base)
                    z.put('roundtrip_z_'+j,sz,s,v.z_base)
                    z.put('send_to_n_vs_self_'+j,n,s,sn)
                    z.put('loss_at_z_vs_self_'+j,sz,s,o)
                    z.put('avg_both_'+j,(n-v.n_base+v.z_base-o)*.5,s)
                    z.put('avg_vs_self_'+j,(n-sn+sz-o)*.5,s)
                    if 'n_half_'+j in v:
                        z.put('half_n_'+j,v['n_half_'+j],s,v.n_base)
                        z.put('half_z_'+j,v.z_base,s,v['z_half_'+j])
                        z.put('half_both_'+j,(v['n_half_'+j]-v.n_base+v.z_base-v['z_half_'+j])*.5,s)
    z.save('interfaces')

def normalization():
    z=Results()
    for tag,df in available('normalization'):
        for ds,g in df.groupby('domain'):
            for k in ['D1','D0','auc','D1_5','D1_30','center_z','peak_z','tail_z','mean_bg_z','fixed_D1','fixed_fp']:
                unit='logit' if k.endswith('_z') else 'per1000' if k=='fixed_fp' else 'pp'
                s=100 if unit=='pp' else 1
                m=g.pivot(index='uid',columns='arm',values=k)
                z.set(tag,ds,k,unit)
                gain=lambda a:m['z_'+a]-m['n_'+a]
                for key in ('free','tied','mean','variance','enc','dec'):
                    z.put(key,m['z_'+key],s,m['n_'+key])
                    if key!='free':z.put('loss_'+key,gain('free'),s,gain(key))
                z.put('interaction',gain('free')-gain('tied'),s,2*gain('free')-gain('mean')-gain('variance'))
    z.save('normalization')

def directed():
    z=Results()
    for tag,df in available('signal_test'):
        for ds,g in df.groupby('domain'):
            for k in ['site_D1','site_D0','unchanged_cut_D1','D1','D0','site_p','site_peak','other_D1','auc','tail_z']:
                unit='logit' if k.endswith('_z') else 'pp'
                s=100 if unit=='pp' else 1
                m=g.pivot(index='uid',columns=['edit','scale'],values=k)
                z.set(tag,ds,k,unit)
                effect=lambda a:m[a]['z']-m[a]['n']
                for edit in g.edit.unique():
                    z.put(edit,m[edit]['z'],s,m[edit]['n'])
                    if edit!='original':z.put('loss_'+edit,effect('original'),s,effect(edit))
                    if edit!='erase':z.put('recover_'+edit,effect(edit),s,effect('erase'))
                for basis in ['std','rgb']:
                    for c in ['r','b']:
                        z.put(basis+'_g-'+c,effect(basis+'_g'),s,effect(basis+'_'+c))
                for a,b in [('g','rb'),('rb','g')]:
                    term=.5*(effect('original')-effect('erase_'+a)+effect('erase_'+b)-effect('erase'))
                    z.put('allocation_'+a,term,s)
    z.save('signal')
    z=Results()
    for tag,df in available('trace_e3' if any(available('trace_e3')) else 'trace_green'):
        for ds,g in df.groupby('domain'):
            g=g.copy()
            g['sum']=g.z31-g.z0
            names=['E0','E1','E2','E3','B']
            if 'E0' in g:
                np.testing.assert_allclose(g[names].sum(axis=1),g['sum'],atol=1e-6)
                keys=['sum']+names
                for i,name in enumerate(names):
                    g[name+'_only']=g['z'+str(2**i)]-g.z0
                    g[name+'_remove']=g.z31-g['z'+str(31-2**i)]
                    keys.extend([name+'_only',name+'_remove'])
            else:
                g['E3_remove']=g.z31-g.z23
                keys=['sum','E3_remove']
                for col in ['energy1','energy2']:
                    part=g[g.site_type=='t'].groupby(['uid','scale'])[col].mean().unstack()
                    z.set(tag,ds,'energy_fraction')
                    z.put(col,part.z,100,part.n)
            for r in ['1','2']:
                g['center'+r]=.5*(g.z31-g['inside'+r]+g['outside'+r]-g.z23)
                g['surround'+r]=g.E3_remove-g['center'+r]
                keys.extend(['center'+r,'surround'+r])
            if 'same_l2' in g:
                for k in ['half_e3','same_l2','same_rms']:
                    g[k]=g[k]-g.z23
                    keys.append(k)
                    if k!='half_e3':
                        g['attenuation_'+k]=g['E3_remove']-g[k]
                        keys.append('attenuation_'+k)
                g['e3rms']=g.e3norm/(16*24*g.scale.map({'n':1.,'z':1.5}))
                energies=g[g.site_type=='t'].groupby(['uid','scale'])[['e3norm','e3rms']].mean().unstack()
                z.set(tag,ds,'energy','activation')
                for e in ['e3norm','e3rms']:z.put(e,energies[e].z,1,energies[e].n)
            m=g.groupby(['uid','site_type','scale'])[keys].mean().unstack(['site_type','scale'])
            for f in ['t','b','gap']:
                z.set(tag,ds,f,'logit')
                for k in keys:
                    v=m[k]
                    h=v[f] if f in ('t','b') else v.t-v.b
                    z.put(k,h.z,1,h.n)
    z.save('trace')

def delivered():
    # Recompute detection after moving one or more green-sensitive pathways within scale.
    from real import shap_matrix
    import math
    from common import CACHE
    z=Results();details=[];points=[]
    names=['E0','E1','E2','E3','B']
    focus=any(available('signal_focus'))
    stem='signal_focus' if focus else 'signal_paths'
    codes=[0,2,8,10,21,23,29,31] if focus else list(range(32))
    bits=[2,8,21] if focus else [1,2,4,8,16]
    if focus:names=['E1','E3','other']
    w=np.zeros((len(codes),len(bits)))
    for i,b in enumerate(bits):
        for j,code in enumerate(codes):
            if code&b:continue
            count=j.bit_count()
            coef=1/(len(bits)*math.comb(len(bits)-1,count))
            w[j,i]-=coef;w[codes.index(code|b),i]+=coef
    if not focus:np.testing.assert_allclose(w,shap_matrix())
    for tag,df in available(stem):
        for ds,g in df.groupby('domain'):
            for metric in ['site_D1','site_D0','unchanged_cut_D1','D1','D0','other_D1',
                           'site_p','site_peak','peak_margin','center_margin','auc','tail_z']:
                unit='logit' if metric.endswith(('_z','_margin')) else 'pp'
                s=100 if unit=='pp' else 1
                m=g.pivot(index='uid',columns=['scale','edit'],values=metric)
                assert not m.isna().any().any() if metric!='other_D1' else True
                for key,v in [('n',m.n),('z',m.z),('delta',m.z-m.n)]:
                    v=v.reindex(columns=codes).dropna()
                    if v.empty:continue
                    z.set(tag,ds,metric+'_'+key,unit)
                    z.put('erased',v[0],s)
                    z.put('intact',v[31],s)
                    z.put('total',v[31],s,v[0])
                    avg=pd.DataFrame(v.to_numpy()@w,columns=names,index=v.index)
                    np.testing.assert_allclose(avg.sum(axis=1),v[31]-v[0],atol=1e-7)
                    for j,n in enumerate(names):
                        z.put(n,avg[n],s)
                        z.put(n+'_only',v[bits[j]],s,v[0])
                        z.put(n+'_remove',v[31],s,v[31-bits[j]])
                    z.put('E3minusE1',avg.E3,s,avg.E1)
                    z.put('E13_only',v[10],s,v[0])
                    z.put('E13_remove',v[31],s,v[21])
                    z.put('E1*E3',.5*(v[10]-v[2]-v[8]+v[0]+v[31]-v[29]-v[23]+v[21]),s)
                    if key=='delta' and metric in ('D1','site_D1','site_D0','center_margin','peak_margin'):
                        avg=avg.assign(tag=tag,domain=ds,metric=metric,erased=v[0],intact=v[31])
                        details.append(avg.reset_index())
            for uid in sorted(g.uid.unique()):
                with np.load(CACHE/stem/tag/(uid+'.npz')) as u:
                    hit=u['targets'][:,1][:,u['pick']]>u['cut'][:,None]
                    h={a:v.astype(np.int8) for a,v in zip(u['arms'],hit)}
                    for j,(y,x) in enumerate(u['pos'][u['pick']]):
                        row=dict(tag=tag,uid=uid,domain=ds,site=j,y=y,x=x)
                        for s in ('n','z'):
                            for e in [0,2,8,10,21,23,29,31]:row[s+str(e)]=h[s+'_'+str(e)][j]
                        points.append(row)
    if details:
        pd.concat(details).to_csv(DATA/'delivery.csv',encoding='utf-8-sig',index=False)
        pd.DataFrame(points).to_csv(DATA/'delivery_points.csv',encoding='utf-8-sig',index=False)
        z.save('delivery')
        rescue_delivery(pd.DataFrame(points))

def rescue_delivery(points):
    # Only count outcomes selected after inference in the first table.
    # An independent outcome definition uses the other network on full images.
    out=[];contrasts=[];z=Results()
    for (tag,ds),p in points.groupby(['tag','domain']):
        gained=p[(p.n31==0)&(p.z31==1)]
        out.append(dict(tag=tag,domain=ds,images=gained.uid.nunique(),sites=len(p),gained=len(gained),
                        **{'remain_'+str(k):int(gained['z'+str(k)].sum()) for k in [0,2,8,10,21,23,29,31]}))
        t=next(k for k in PRIMARY if k!=tag)
        y=p.merge(rd('points_'+t)[['uid','y','x','dn','dz']],on=['uid','y','x'],validate='1:1')
        assert len(y)==len(p)
        mm=y[y.dn==0].copy()
        z.set(tag,ds,'held_outcome_'+t)
        for k,name in [(23,'withdraw_E3'),(29,'withdraw_E1'),(0,'erase_all_green')]:
            mm['change']=(mm.z31-mm['z'+str(k)])-(mm.n31-mm['n'+str(k)])
            c=mm.groupby(['uid','dz']).change.mean().unstack().dropna()
            z.put(name,c[1],100,c[0])
            contrasts.extend(dict(tag=tag,domain=ds,uid=uid,outcome=t,edit=name,
                                  found=row[1],miss=row[0]) for uid,row in c.iterrows())
    pd.DataFrame(out).to_csv(DATA/'delivery_rescued.csv',encoding='utf-8-sig',index=False)
    pd.DataFrame(contrasts).to_csv(DATA/'delivery_by_photo.csv',encoding='utf-8-sig',index=False)
    z.save('delivery_rescued')

def probe_controls():
    z=Results()
    tags=['F0','I27','M27','R1','R2','R3']
    p=[d for tag,d in available('probe',tags)]
    if len(p)!=len(tags):return
    q=pd.concat(p,ignore_index=True)
    for (ds,mode,layer),g in q[q.learn=='both'].groupby(['domain','mode','layer']):
        v=g.pivot(index='uid',columns='tag',values='delta')
        ref=v[['R1','R2','R3']].mean(axis=1)
        for t in ['F0','I27','M27']:
            z.set(t,ds,mode+'_minus_random')
            z.put(layer,v[t],100,ref)
            if t!='F0':
                z.set(t,ds,mode+'_minus_F0')
                z.put(layer,v[t],100,v.F0)
        z.set('Ravg',ds,mode)
        z.put(layer,ref,100)
    z.save('probe_control')

if __name__=='__main__':
    transfer();pitch();context();density();stripe();blocks();readout();contrast();interfaces();normalization()
    directed();probe_controls();delivered();density_interaction()
