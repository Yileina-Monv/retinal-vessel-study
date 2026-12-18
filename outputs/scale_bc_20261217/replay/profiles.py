"""Where do paired detections change? Real profiles, localization, heterogeneity and specificity."""
from common import *
from stats import rd,Results,describe
from real import sites
from precision import exactpath
import pandas as pd

def collect_sites(tag):
    # One fixed angular grid, same centers and the same direction on RGB, truth and both predictions.
    loc={k:sites(k) for k in ('near','mid','far')}
    out=[];margins=[]
    dist=np.arange(-5,5.001,.5,dtype=np.float32)
    for row in cohort():
        if not row['n']:continue
        uid=row['uid'];ds=row['domain'];r=Ref(row)
        with np.load(exactpath(tag,uid)) as z:
            assert z['s1'].dtype==np.float32
            native,zoom=[z[k] for k in ['s1','s1.5']]
        gn=r.remap(rgb(uid)[:,:,1].copy().astype('float32'))/255
        raw=np.stack([gn,native,zoom],axis=-1)
        # A target competing with the top 3% of background scores vs all backgrounds.
        # This background set is re-ranked independently for each prediction.
        for scale,pr in [('native',native),('zoom',zoom)]:
            cr,bg=r.nearest_values(pr)
            b=np.sort(bg)
            h=threshold(bg,row['ring'])
            k=max(1,round(len(b)*.03))
            d=cv2.distanceTransform((~r.v).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[r.neg]
            hi=bg>h
            assert hi.sum()
            v=pr[r.near]
            margins.append(dict(uid=uid,tag=tag,domain=ds,arm=scale,pAUC3=auc(v,b[-k:]),
                    pAUC3peak=auc(cr.max(1),b[-k:]),bulk_auc=auc(v,b[:-k]),
                    center=rate(v),peak=rate(cr.max(1)),peak0=rate(v==cr.max(1)),
                    above_bg=rate(logit(v)-logit(h)),above_bg_peak=rate(logit(cr.max(1))-logit(h)),
                    bg_median=float(np.median(bg)),fp_dist=rate(d[hi]),
                    fp_rim=rate(d[hi]<1.5),fp_far=rate(d[hi]>3),n_bg=len(bg),used=hi.sum()))
        for kind,collection in loc.items():
            group=collection.get(uid,[])
            if not group:continue
            xy=np.array([[a['x'],a['y']] for a in group])
            tangent=np.array([[a['tx'],a['ty']] for a in group])@np.linalg.inv(r.aff[:,:2]).T
            tv=tangent/np.linalg.norm(tangent,axis=1)[:,None]
            normal=np.column_stack([-tv[:,1],tv[:,0]])
            coord=(xy[:,None]+dist[None,:,None]*normal[:,None]).astype('float32')
            vals=cv2.remap(raw,coord,None,cv2.INTER_LINEAR)
            for j,a in enumerate(group):
                for q,pos in enumerate(dist):
                    out.append(dict(uid=uid,domain=ds,tag=tag,kind=kind,site=a['site'],distance=pos,
                                green=vals[j,q,0],native=vals[j,q,1],zoom=vals[j,q,2]))
    table(DATA/f'profiles_{tag}.csv',out)
    table(DATA/f'margins_{tag}.csv',margins)
    print(tag,'profiles',len(out),'margins',len(margins),flush=True)

def summarize():
    z=Results();p=Results();site=Results();detail=[]
    for tag in ('I27','M27'):
        for ds,g in rd('margins_'+tag).groupby('domain'):
            m=g.pivot(index='uid',columns='arm')
            for k in ('pAUC3','pAUC3peak','bulk_auc','center','peak','peak0','above_bg','above_bg_peak','fp_dist','fp_rim','fp_far'):
                unit='logit' if k.startswith('above') else ('reference px' if k=='fp_dist' else 'pp')
                z.set(tag,ds,'whole',unit)
                z.put(k,m[k].zoom,100 if unit=='pp' else 1,m[k].native)
            points=rd('points_'+tag)
            points=points.query('domain == @ds').copy()
            for k,a,b in [('D1','dn','dz'),('D0','d0n','d0z')]:
                points['gain']=(points[b]>points[a]).astype(int)
                points['loss']=(points[b]<points[a]).astype(int)
                points['stay']=(points[b]&points[a]).astype(int)
                points['absent']=1-points[['gain','loss','stay']].sum(axis=1)
                points['net']=points[b]-points[a]
                points['narrow']=points.W<2.4
                points['dark']=points.contrast>0
                points['above_median']=points.contrast>points.groupby('uid').contrast.transform('median')
                p.set(tag,ds,k)
                for col in ('gain','loss','stay','absent','net'):
                    u=points.groupby('uid')[col].mean()
                    p.put(col,u,100,points=int(points[col].sum()))
                sc0,sc1=(points.npeak,points.zpeak) if k=='D1' else (points.native,points.zoom)
                # All four observed score/threshold combinations, magnitudes on the raw probability scale.
                for status,idx in [('gain',points.gain==1),('loss',points.loss==1)]:
                    pos=sc1 if status=='gain' else sc0
                    neg=sc0 if status=='gain' else sc1
                    to=points.tz if status=='gain' else points.tn
                    frm=points.tn if status=='gain' else points.tz
                    bins={'target_only':(pos>frm)&(neg<=to),'tail_only':(pos<=frm)&(neg>to),
                          'either':(pos>frm)&(neg>to),'both_needed':(pos<=frm)&(neg<=to)}
                    assert sum((idx&flag).sum() for flag in bins.values())==idx.sum()
                    bins['no_signal_increase']=pos<=neg
                    for label,flag in bins.items():
                        v=(idx&flag).astype(int)
                        p.put(status+'_'+label,v.groupby(points.uid).mean(),100,points=int(v.sum()))
                for flag in ('dark','above_median','narrow'):
                    m=points.groupby(['uid',flag]).net.mean().unstack().dropna()
                    p.put('difference_'+flag,m[True],100,m[False])
                for key,v in points.groupby('uid'):
                    detail.append(dict(tag=tag,domain=ds,uid=key,metric=k,n=len(v),**{c:int(v[c].sum()) for c in ['gain','loss','stay','absent','net']}))
        for (ds,kind),g in rd('profiles_'+tag).groupby(['domain','kind']):
            gg=g.copy();gg['d']=abs(g.distance)
            m=gg.groupby(['uid','d'])[['native','zoom','green']].mean().unstack()
            site.set(tag,ds,kind)
            for d in sorted(gg.d.unique()):
                site.put('abs_'+str(d),m.zoom[d],100,m.native[d])
            for d in [1.,2.,3.,4.]:
                site.put('contrast_'+str(d),m.zoom[0]-m.zoom[d],100,m.native[0]-m.native[d])
    table(DATA/'transitions.csv',detail)
    z.save('rank');site.save('profiles');p.save('transitions')
    # Sensitivity by common photographs; compare the *change*, not unpaired levels.
    z=Results()
    for tag in ('I27','M27','I28','I29','M28'):
        if not (DATA/f'whole_{tag}.csv').exists():continue
        for ds,g in rd('whole_'+tag).groupby('domain'):
            m=g.pivot(index='uid',columns='arm')
            def delta(a):return m[a]['s1.5']-m[a]['s1']
            z.set(tag,ds,'paired')
            for a,b in [('D1','mid_D1'),('D1','far_D1'),('D0','mid_D0'),('D0','far_D0'),
                        ('far_D1','far_mid_D1'),('mid_D1','far_mid_D1')]:
                z.put(a+'-vs-'+b,delta(a),100,delta(b))
    z.save('specificity')

def far_pixels():
    from skimage.morphology import skeletonize
    data=[];cases=[]
    for row in cohort():
        if not row['n']:continue
        r=Ref(row);uid=row['uid']
        valid=r.far&r.v
        sk=skeletonize(r.v)&valid
        assert not (r.fine&~sk).any()
        rim=(cv2.erode(r.v.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))==0)
        parts={'fine':r.fine,'other_skeleton':sk&~r.fine,'edge':(valid&~sk)&rim,'inside':(valid&~sk)&~rim}
        assert np.array_equal(sum(a.astype('uint8') for a in parts.values()),valid)
        for tag in ('I27','M27'):
            with np.load(exactpath(tag,uid)) as z:
                y=z['s1']>=.5;w=z['s1.5']>=.5
            den=int(valid.sum())
            ids=dict(uid=uid,tag=tag,domain=row['domain'])
            for name,mask in list(parts.items())+[('total',valid)]:
                n=mask.sum()
                a=int(y[mask].sum());b=int(w[mask].sum())
                data.append(dict(**ids,part=name,n=n,den=den,native=a/n if n else np.nan,zoom=b/n if n else np.nan,
                            share=n/den,contribution=(b-a)/den,change=b-a,
                            plus=int((mask&w&~y).sum()),minus=int((mask&y&~w).sum())))
            new_centres=parts['fine']&~y&w
            lost_edges=parts['edge']&y&~w
            def adjacent(a):return cv2.dilate(a.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))).view(bool)
            cases.append(dict(**ids,new_centres=new_centres.sum(),lost_edges=lost_edges.sum(),
                         gain_near_edge_loss=(new_centres&adjacent(lost_edges)).sum(),
                         loss_near_gain=(lost_edges&adjacent(new_centres)).sum()))
    table(DATA/'far_pixels.csv',data);table(DATA/'far_neighbors.csv',cases)
    z=Results()
    for (tag,ds),g in pd.DataFrame(data).groupby(['tag','domain']):
        v=g.pivot(index='uid',columns='part',values='contribution')
        np.testing.assert_allclose(v.total,v.drop(columns='total').sum(axis=1),atol=1e-8)
        u=rd('whole_'+tag).pivot(index='uid',columns='arm',values='far_recall').loc[v.index]
        np.testing.assert_allclose(v.total,u['s1.5']-u.s1,atol=1e-8)
        for name,f in g.groupby('part'):
            w=f.set_index('uid')
            z.set(tag,ds,name)
            z.put('share',w.share,100)
            z.put('recall',w.zoom,100,w.native)
            z.put('contribution',w.contribution,100)
            z.put('gain',w.plus/w.den,100)
            z.put('loss',w.minus/w.den,100)
    z.save('far_pixels')

if __name__=='__main__':
    for tag in ('I27','M27'):collect_sites(tag)
    summarize();far_pixels()
