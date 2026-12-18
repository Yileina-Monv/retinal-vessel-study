"""Exploratory link between an idealized stripe and the measured green profile.

Use the *other* corpus for the template response surface. No output from a real
case is used to fit its width, amplitude or predicted response. All sites are
kept in the CSV, including weak fits and optima on a boundary.
"""
from common import *
from stats import rd,Results,OUT
from real import sites
from scipy.stats import spearmanr
import pandas as pd
from functools import lru_cache

U=np.linspace(-5,5,41)
ALONG=np.linspace(-1.5,1.5,7)
WIDTH=np.geomspace(.75,8,50)
OFFSET=np.linspace(-1,1,9)
@lru_cache(maxsize=32)
def design(px):
    # Gaussian trough with free baseline and linear gradient. Fit on raw RGB via
    # bilinear transverse samples, not on a vessel prediction or a resized mask.
    widths=np.repeat(WIDTH,len(OFFSET))
    offsets=np.tile(OFFSET,len(WIDTH))
    g=-np.exp(-4*np.log(2)*((U[None]-offsets[:,None])*px/widths[:,None])**2)
    base=np.stack([np.ones_like(U),U],axis=1)
    high=np.eye(len(U))-base@np.linalg.pinv(base)
    v=g@high
    return g,v,high,base,widths,offsets

def fit(profile,px):
    g,v,high,base,widths,offsets=design(px)
    x=profile@high
    amp=np.maximum(0.,(v@x)/(v*v).sum(1))
    explained=amp**2*(v*v).sum(1)
    i=explained.argmax()
    level,slope=np.linalg.lstsq(base,profile-amp[i]*g[i],rcond=None)[0]
    q=float(explained[i]/max(1e-12,x@x))
    fwhm=widths[i]
    return dict(fwhm=fwhm,offset=offsets[i],strength=amp[i]/max(level,.05),
                level=level,slope=slope,fit_q=q,stable=int(q>=.6 and WIDTH[0]<fwhm<WIDTH[-1] and abs(offsets[i])<1))
def extract():
    rows=[];meta={r['uid']:r for r in cohort()}
    for uid,ls in sites('near').items():
        px=meta[uid]['scale_px']
        photo=rgb(uid)[:,:,1].copy().astype(np.float32)/255
        xy=np.array([[p['cx'],p['cy']] for p in ls])
        tangent=np.array([[p['tx'],p['ty']] for p in ls])
        normal=np.stack([-tangent[:,1],tangent[:,0]],1)
        coords=xy[:,None,None]+px*(tangent[:,None,None]*ALONG[None,:,None,None]+normal[:,None,None]*U[None,None,:,None])
        q=cv2.remap(photo,coords.reshape(-1,len(U),2).astype(np.float32),None,cv2.INTER_LINEAR)
        for p,pr in zip(ls,q.reshape(len(ls),-1,len(U)).mean(1)):
            rows.append(dict(uid=uid,domain=p['domain'],site=p['site'],scale_px=px,**fit(pr,px)))
    table(DATA/'width.csv',rows)
def expectation(tmpl,w,c):
    grid=tmpl.columns.to_numpy()
    def fixed(s,width):
        v=tmpl.loc[s]
        weak,strong=(np.interp(np.log(width),np.log(grid),v.loc[f]) for f in [.12,.26])
        return weak+(strong-weak)*np.clip((c-.12)/.14,0.,1.)
    return fixed(1.5,1.5*w)-fixed(1,w)

def summarize():
    w=rd('width')
    z=Results();rows=[]
    for tag in ('I27','M27'):
        syn=rd('stripes_'+tag).query('arm=="fixed"')
        measured=rd('measured_'+tag).query('arm=="painted"') if (DATA/('measured_'+tag+'.csv')).exists() else None
        real=rd('contrast_'+tag)
        obs=real.pivot(index=['uid','site'],columns=['arm','scale'],values='target')
        hit=rd('points_'+tag)
        k=rd('sites_near')[['uid','site','x','y']]
        k=k.merge(hit[['uid','x','y','dn','dz']],on=['uid','x','y'],how='left',validate='1:1')
        k['D1']=k.dz-k.dn
        a=w.merge(k[['uid','site','D1']],on=['uid','site'],validate='1:1').set_index(['uid','site'])
        a['raw']=obs['original'].z-obs['original'].n
        a['signal']=a.raw-(obs['erase'].z-obs['erase'].n)
        assert len(a)==838 and a[['raw','signal','D1']].notna().all().all()
        for ds,g in a.groupby('domain'):
            g=g.copy()
            tmpl=syn[syn.domain!=ds].groupby(['scale','contrast','width']).dz.mean().unstack()
            g['forecast_pilot']=expectation(tmpl,g.fwhm,g.strength)
            if measured is not None:
                from scipy.interpolate import RegularGridInterpolator
                curve=measured[measured.domain!=ds].groupby(['scale','contrast','width']).dz.mean().unstack('scale')
                gain=(curve[1.5]-curve[1.]).unstack()
                ci=gain.index.to_numpy();wi=gain.columns.to_numpy()
                f=RegularGridInterpolator((ci,wi),gain.values)
                g['forecast']=f(np.stack([g.strength.clip(ci.min(),ci.max()),g.fwhm.clip(wi.min(),wi.max())],axis=1))
                g['in_range']=g.strength.between(ci.min(),ci.max())&g.fwhm.between(wi.min(),wi.max())
            else:
                g['forecast']=g['forecast_pilot']
                g['in_range']=((g.fwhm>=.8)&(g.fwhm*1.5<=9.1125)&(g.strength>=.12)&(g.strength<=.26))
            g['tag']=tag
            rows.append(g.reset_index())
            good=g[g.stable==1]
            groups=[('all',g),('good',good),('range',good[good.in_range])]
            if ds=='MAPLES':
                groups.extend([('low_density',good[good.scale_px<=1.3]),('high_density',good[good.scale_px>1.3])])
            for group,f in groups:
                if f.empty:continue
                d=f.groupby('uid')[['fwhm','strength','forecast','raw','signal','D1']].mean()
                print(tag,ds,group,'points',len(f),'images',len(d),'medians',f[['fwhm','strength','fit_q']].median().round(2).values,flush=True)
                # Correlations are against one average per image. Intervals bootstrap the same unit.
                rng=np.random.default_rng(20261217)
                if len(d)<12:continue
                from scipy.stats import rankdata
                idx=rng.integers(0,len(d),size=(20000,len(d)))
                def ranks(k):
                    vals=rankdata(d[k].to_numpy()[idx],axis=1)
                    return (vals-vals.mean(1,keepdims=True)).astype('f')
                ranks_by={k:ranks(k) for k in d}
                for x in ['forecast','fwhm','strength']:
                    for y in ['raw','signal','D1']:
                        if min(d[x].nunique(),d[y].nunique())<3:continue
                        m,n=ranks_by[x],ranks_by[y]
                        bot=np.sqrt((m*m).sum(1)*(n*n).sum(1))
                        rho=(m*n).sum(1)[bot>0]/bot[bot>0]
                        l,h=np.quantile(rho,[.025,.975])
                        z.rows.append(dict(tag=tag,domain=ds,series=group,unit='Spearman',
                            metric=x+'_'+y,images=len(d),points=len(f),mean=spearmanr(d[x],d[y]).statistic,lo=l,hi=h))
    pd.concat(rows).to_csv(DATA/'stripe_transfer.csv',index=False,encoding='utf-8-sig')
    z.save('stripe_transfer')
if __name__=='__main__':
    extract();summarize()
