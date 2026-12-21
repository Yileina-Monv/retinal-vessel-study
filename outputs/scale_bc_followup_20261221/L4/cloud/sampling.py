"""Cross optical smoothing and input sampling within photograph, then change only network scale."""
from support import *
from paired import run
from gridded import back
from width import extract
from scipy.stats import spearmanr,rankdata
from stats import weights
from functools import lru_cache
import cv2
@lru_cache(maxsize=4)
def kernel(sig):
    h=math.ceil(4*sig)
    grid=torch.arange(-h,h+1,dtype=torch.float32,device='cuda')
    w=torch.softmax(-.5*(grid/sig)**2,dim=0)
    return h,w[None,None,None,:].repeat(3,1,1,1).contiguous()
def smooth(t,sig):
    if sig==0:return t
    with torch.autocast('cuda',enabled=False):
        h,w=kernel(sig)
        v=F.conv2d(F.pad(t.float(),(h,h,0,0),mode='reflect'),w,groups=3)
        z=F.conv2d(F.pad(v,(0,0,h,h),mode='reflect'),w.transpose(2,3),groups=3)
        return z
def branches(m,t,verify):
    n=t.shape[-1]
    assert n==384
    for k,sig in enumerate([0.,.8,1.6]):
        orig=smooth(t,sig)
        if verify:torch.testing.assert_close(smooth(torch.ones_like(t),sig),torch.ones_like(t),rtol=0,atol=1e-6)
        with torch.autocast('cuda',enabled=False):
            low=F.interpolate(orig.float(),size=(256,256),mode='bilinear',align_corners=False,antialias=True)
            via=up(low,1.5)
        for source,key in [(orig,'raw'),(via,'low')]:
            for s,v in [(1.,'n'),(1.5,'z')]:
                yield f'b{k}_{key}_{v}',back(m(up(source,s)),n)
        yield f'b{k}_direct_z',back(m(up(low,2.25)),n)
        if k==0:yield 'b0_raw_h',back(m(up(orig,2.25)),n)
def rank_stats(x,y):
    good=np.isfinite(x)&np.isfinite(y);x=x[good];y=y[good]
    return float(spearmanr(x,y).statistic) if len(x)>3 and np.ptp(x)>0 and np.ptp(y)>0 else None
def analyze():
    extract()
    widths=read('width')
    assert len(widths)==806
    q=widths.groupby('uid')[['level','fwhm','strength','fit_q']].median()
    q['stable_fwhm']=widths.query('stable==1').groupby('uid').fwhm.median()
    meta=read('cohort').set_index('uid')
    out=[];pairs=[];associations=[];checks=[]
    for tag in TAGS:
        a=read('sampler_'+tag)
        assert len(a)==121*16 and not a.duplicated(['uid','arm']).any()
        assert set(a.uid)==set(r['uid'] for r in ROSTER)
        testscores(a)
        ctl=read('pitch_steps_'+tag).query("arm in ('native','zoom')").copy()
        ctl['arm']=ctl.arm.map({'native':'b0_raw_n','zoom':'b0_raw_z'})
        base=ctl.merge(a,on=['uid','domain','tag','arm'],suffixes=('_p','_s'),validate='1:1')
        assert len(base)==242
        np.testing.assert_allclose(base.D1_p,base.D1_s,atol=1e-9,rtol=0)
        checks.append(dict(tag=tag,images=a.uid.nunique(),endpoints=len(base)))
        for ds,g in a.groupby('domain'):
            for name in ['D1','D0','D1_5','D1_30','auc','fixed_D1','center_z','tail_z']:
                v=g.pivot(index='uid',columns='arm',values=name)
                assert np.isfinite(v.values).all()
                subsets={'all':v,'min5':v[meta.n.reindex(v.index)>=5]}
                if ds=='MAPLES':
                    hi=meta.scale_px.reindex(v.index)>1.3
                    subsets.update(sparse=v[~hi],dense=v[hi])
                for group,d in subsets.items():
                    if len(d)<2:continue
                    def add(key,val):
                        z=name.endswith('_z')
                        row(out,tag,ds,name+'_'+group,key,val,'logit' if z else 'pp',1 if z else 100)
                    dif={}
                    for kind in ['raw','low']:
                        for k in range(3):
                            p=f'b{k}_{kind}_'
                            delta=d[p+'z']-d[p+'n']
                            dif[k,kind]=delta
                            for scale in ['n','z']:
                                add(p+scale,d[p+scale])
                                if k>0:add(p+'blur_'+scale,d[p+scale]-d[f'b0_{kind}_{scale}'])
                            add(p+'gain',delta)
                            if k>0:add(p+'blur_change',delta-dif[0,kind])
                    for k in range(3):
                        add(f'b{k}_sampling_change',dif[k,'low']-dif[k,'raw'])
                        add(f'b{k}_direct_gain',d[f'b{k}_direct_z']-d[f'b{k}_low_n'])
                        add(f'b{k}_direct_minus_via',d[f'b{k}_direct_z']-d[f'b{k}_low_z'])
                        if k>0:add(f'b{k}_interaction',dif[k,'low']-dif[k,'raw']-dif[0,'low']+dif[0,'raw'])
                    if name=='D1' and group=='all':
                        zz=pd.DataFrame(dict(tag=tag,domain=ds,base=dif[0,'raw'],blur=dif[2,'raw'],low=dif[0,'low'],
                                  blur_change=dif[2,'raw']-dif[0,'raw'],sampling_change=dif[0,'low']-dif[0,'raw']))
                        zz=zz.join(meta[['scale_px','n']]).join(q)
                        pairs.append(zz.reset_index())
                        for feat in ['scale_px','fwhm','level','stable_fwhm','strength']:
                            for target in ['base','blur_change','sampling_change']:
                                x=zz[[feat,target]].dropna()
                                associations.append(dict(tag=tag,domain=ds,feature=feat,endpoint=target,
                                             images=len(x),rho=rank_stats(x[feat],x[target])))
    write(pd.concat(pairs),RAW/'sampling_images.csv')
    write(pd.DataFrame(associations),SUM/'sampling_associations.csv')
    combined('sampling',[pd.DataFrame(out)],['D1_all'],['b0_raw_gain','b2_raw_gain','b2_raw_blur_change','b0_sampling_change','b2_interaction'])
    save_audit('sampling',arms=16,checks=checks,paired_images=121,sites=int(len(widths)))
def image_features(uid):
    # Only the pre-inference image, no masks, predictions, grid transform or labels.
    a=rgb(uid)
    g=a[:,:,1].astype('float32')/255.
    support=(a.max(2)>10).astype('uint8')
    ok=cv2.erode(support,np.ones((21,21),'uint8')).astype(bool)
    blur1=cv2.GaussianBlur(g,(0,0),1.)
    blur3=cv2.GaussianBlur(g,(0,0),3.)
    q=np.percentile(g[ok],[10,50,90])
    energy1=np.sqrt(np.mean((g[ok]-blur1[ok])**2))
    energy2=np.sqrt(np.mean((blur1[ok]-blur3[ok])**2))
    return [np.log(a.shape[1]),np.log(a.shape[0]),q[1],q[2]-q[0],np.log(energy1+1e-6),np.log(energy2+1e-6)]
def screen():
    fields=['log_w','log_h','green','iqr_10_90','high','mid']
    x=pd.DataFrame([dict(uid=r['uid'],domain=r['domain'],**dict(zip(fields,image_features(r['uid'])))) for r in ROSTER]).set_index('uid').sort_index()
    assert len(x)==121 and np.isfinite(x[fields]).all().all()
    f=csvread(RAW/'recombine.csv')
    scores=[];coef=[];perf=[];details=[]
    for tag in TAGS:
        a=f[f.name==tag+'7'].pivot(index='uid',columns='scale',values='D1')
        y=a[1.5]-a[1.]
        assert x.index.equals(y.index)
        for domain in ['IDRiD','MAPLES']:
            tr=x.domain!=domain
            source=x[tr];dest=x[~tr]
            assert set(source.index).isdisjoint(dest.index)
            mu=source[fields].mean();sd=source[fields].std(ddof=0).clip(lower=.02)
            train=((source[fields]-mu)/sd).to_numpy()
            target=((dest[fields]-mu)/sd).to_numpy()
            mean=y[tr].mean()
            # Fixed, fairly strong regularization. Squared error averaged over training photos plus .5||b||².
            beta=np.linalg.solve(train.T@train+len(train)*.5*np.eye(len(fields)),train.T@(y[tr]-mean).to_numpy())
            pred=pd.Series(mean+target@beta,index=dest.index)
            chosen=pred>0
            gain=y[~tr]
            actual=gain*chosen
            for k,w in [('zoom_all',gain),('selected_vs_native',actual),('selected_vs_zoom',actual-gain),
                        ('zoom_fraction',chosen.astype(float)),('positive_fraction',(gain>0).astype(float)),
                        ('oracle_only',gain.clip(lower=0)),('mae_fitted',(pred-gain).abs()),('mae_mean',(gain-mean).abs()),
                        ('mae_change',(pred-gain).abs()-(gain-mean).abs())]:
                row(scores,tag,domain,'transfer',k,w)
            perf.append(dict(tag=tag,train=source.domain.iloc[0],target=domain,ntrain=len(source),ntarget=len(dest),
                        selected=int(chosen.sum()),rho=rank_stats(pred,gain),gain_mean=gain.mean(),pred_mean=pred.mean()))
            for key,v in zip(fields,beta):coef.append(dict(tag=tag,target=domain,covariate=key,mean=mu[key],sd=sd[key],coef=v,intercept=mean))
            details.append(pd.DataFrame(dict(tag=tag,domain=domain,true_delta=gain,predicted=pred,zoom=chosen.astype(int))).reset_index())
    write(x.reset_index(),RAW/'photo_features.csv')
    write(pd.concat(details),RAW/'screen_images.csv')
    write(pd.DataFrame(perf),SUM/'screen_rank.csv')
    write(pd.DataFrame(coef),SUM/'screen_coefficients.csv')
    combined('screen',[pd.DataFrame(scores)],['transfer'],['selected_vs_zoom','zoom_fraction','mae_change'])
    save_audit('screen',features=fields,model='fixed ridge 0.5 on standardized features, minimum SD 0.02',
               cohorts_disjoint=True,exclusion='D1 only defined for positive images',reused_development_photos=True)
if __name__=='__main__':
    for tag in TAGS:run('sampler',tag,False,(384,branches))
    analyze()
    from scale_link import compare
    compare()
    screen()