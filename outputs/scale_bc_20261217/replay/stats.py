"""Image-level paired summaries, averaging sites or repeats inside images before resampling."""
from pathlib import Path
from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
import math
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
OUT=HERE/'results'
TAGS=['I27','M27','I28','I29','M28']
PRIMARY=TAGS[:2]
DM=['IDRiD','MAPLES']
def rd(name):
    return pd.read_csv(DATA/(name+'.csv'),dtype={'uid':str})
def available(kind,tags=TAGS):
    for tag in tags:
        if (DATA/f'{kind}_{tag}.csv').exists():yield tag,rd(f'{kind}_{tag}')
@lru_cache(maxsize=30)
def weights(n):
    # Frequencies are equivalent to the index bootstrap, and shared across all paired contrasts.
    return np.random.default_rng(20261217+n).multinomial(n,np.full(n,1/n),size=20000).astype('f')/n
def describe(x):
    a=np.asarray(x,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a):return dict(images=0)
    low,high=np.quantile(weights(len(a))@a.astype('f'),[.025,.975])
    return dict(images=len(a),mean=a.mean(),lo=low,hi=high,median=np.median(a),
                pos=int(sum(a>1e-8)),tie=int(sum(abs(a)<=1e-8)),neg=int(sum(a< -1e-8)),
                loo_min=(a.sum()-a.max())/(len(a)-1) if len(a)>1 else np.nan,
                loo_max=(a.sum()-a.min())/(len(a)-1) if len(a)>1 else np.nan)
class Results:
    def __init__(self):self.rows=[]
    def set(self,tag,domain,series='',unit='pp'):
        self.pre=dict(tag=tag,domain=domain,series=series,unit=unit)
    def put(self,metric,x,scale=1,y=None,**kwargs):
        if isinstance(x,pd.Series) and not x.index.is_unique:
            raise AssertionError((self.pre,metric))
        vals=scale*x
        a=b=np.nan
        if y is not None:
            vals=scale*(x-y)
            valid=np.isfinite(vals)
            a=scale*x[valid].mean();b=scale*y[valid].mean()
        self.rows.append(dict(**self.pre,metric=metric,left=a,right=b,**kwargs,**describe(vals)))
    def save(self,name):
        if self.rows:
            OUT.mkdir(exist_ok=True)
            pd.DataFrame(self.rows).to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def total():
    z=Results()
    for tag,df in available('whole'):
        for ds,g in df.groupby('domain'):
            m=g.pivot(index='uid',columns='arm')
            for k in ['D1','D0','auc','fixed_D1','fixed_D0','D1_5','D1_30','center_z','peak_z','tail_z',
                      'mean_bg_z','fixed_fp','dice','far_recall','far_D1','far_D0','mid_D1','mid_D0','far_mid_D1','far_fpr']:
                unit='logit' if k.endswith('_z') else 'per1000' if k in ('fixed_fp','far_fpr') else 'pp'
                for src,dest in [('s1','s1.5'),('s1','post'),('s1.5','direct')]:
                    if dest not in m[k]:continue
                    z.set(tag,ds,dest+'-'+src,unit)
                    x=m[k][dest];y=m[k][src]
                    if k=='tail_z':x=x.where(m['n']['s1']>0)
                    z.put(k,x,100 if unit=='pp' else 1,y)
            for k in ['D1','D0']:
                z.set(tag,ds,'min5')
                ok=m['n']['s1']>=5
                z.put(k,m[k]['s1.5'][ok],100,m[k]['s1'][ok])
                s=m.loc[m['n']['s1']>0]
                den=s['n']['s1']
                z.set(tag,ds,'pooled')
                a=s[k]['s1.5'];b=s[k]['s1']
                row=describe(100*(a-b))
                w=weights(len(a));num=w@np.array((a-b)*den,dtype='f')
                row.update(mean=100*((a-b)*den).sum()/den.sum(),
                           median=np.nan,loo_min=np.nan,loo_max=np.nan)
                row['lo'],row['hi']=np.percentile(100*num/(w@np.array(den,dtype='f')),[2.5,97.5])
                z.rows.append(dict(**z.pre,metric=k,left=100*(a*den).sum()/den.sum(),right=100*(b*den).sum()/den.sum(),**row))
            z.set(tag,ds,'D1-minus-D0')
            z.put('tolerance',m['D1']['s1.5']-m['D0']['s1.5'],100,m['D1']['s1']-m['D0']['s1'])
    z.save('whole')
def tails():
    z=Results()
    for tag,df in available('attribution'):
        for (ds,metric),g in df.groupby(['domain','metric']):
            z.set(tag,ds,metric)
            for k in ('signal3','rim3','other3','target','tail','adj_target','adj_tail','delta','exact','rounding'):
                z.put(k,g.set_index('uid')[k],100)
    for tag,df in available('edges'):
        for ds,g in df.groupby('domain'):
            m=g.pivot(index='uid',columns='arm')
            for k in ['edge_of_fp','edge_frac','rim_fixed','other_fixed','rim_auc','other_auc','rim_q_z','other_q_z','d1_rim','d1_other']:
                unit='logit' if k.endswith('_z') else 'per1000' if k.endswith('fixed') else 'pp'
                z.set(tag,ds,'background',unit)
                z.put(k,m[k]['s1.5'],100 if unit=='pp' else 1,m[k]['s1'])
    z.save('scores')
def real():
    z=Results();path=Results()
    for kind in ['near','mid','far']:
        for tag,df in available('real_'+kind):
            for ds,g in df.groupby('domain'):
                a=g.groupby('uid').mean(numeric_only=True)
                for unit,suf,mag in [('logit','',1),('pp','p',100)]:
                    z.set(tag,ds,kind,unit)
                    for k in ['width','length','both','widefield','thin','short','narrow','width125','width2','length2',
                              'width_cubic','length_cubic','both_cubic','widefield_x','widefield_y','sham']:
                        if 't_'+k not in a:continue
                        t,b='t'+suf+'_','b'+suf+'_'
                        z.put(k+'_t',a[t+k],mag,a[t+'base'])
                        z.put(k+'_b',a[b+k],mag,a[b+'base'])
                        z.put(k+'_gap',a[t+k]-a[b+k],mag,a[t+'base']-a[b+'base'])
                    for i,j in [('width','length'),('widefield','both'),('width_cubic','length_cubic'),
                                ('widefield_x','widefield_y'),('width','thin')]:
                        if t+i not in a or t+j not in a:continue
                        z.put(i+'-'+j+'_t',a[t+i],mag,a[t+j])
                        z.put(i+'-'+j+'_gap',a[t+i]-a[b+i],mag,a[t+j]-a[b+j])
    z.save('shape')
    for kind in ['paths_near','globalpaths']:
        for tag,df in available(kind):
            if kind=='globalpaths':df['warp']='whole'
            for (ds,warp),g in df.groupby(['domain','warp']):
                g=g.copy()
                g['sum']=g.z31-g.z0
                assert max(abs(g[['E0','E1','E2','E3','B']].sum(axis=1)-g['sum']))<.00002
                for i,n in enumerate(['E0','E1','E2','E3','B']):
                    g[n+'_only']=g['z'+str(2**i)]-g.z0
                    g[n+'_remove']=g.z31-g['z'+str(31-2**i)]
                m=g.groupby(['uid','site_type']).mean(numeric_only=True).unstack()
                path.set(tag,ds,warp,'logit')
                for k in ['sum']+[a+b for a in ['E0','E1','E2','E3','B'] for b in ('','_only','_remove')]:
                    for side in ('t','b'):path.put(k+'_'+side,m[k][side])
                    path.put(k+'_gap',m[k]['t'],1,m[k]['b'])
    path.save('paths')
def phase():
    z=Results()
    for tag,df in available('layers'):
        for ds,g in df.groupby('domain'):
            m=g.pivot(index='uid',columns='arm')
            for k in ['D1','D0','auc','center_z','fixed_D1','tail_z']:
                unit='logit' if k.endswith('_z') else 'pp'
                z.set(tag,ds,k,unit)
                v=m[k];s=1 if unit=='logit' else 100
                for a,b in [('zoom','native'),('z_mean4','n_mean4'),('z_native_stats','native'),
                            ('zoom','n_zoom_stats'),('n_mean4','native'),('z_mean4','zoom')]:
                    z.put(a+'-'+b,v[a],s,v[b])
                zn=v[['zoom','z_p10','z_p01','z_p11']].to_numpy()
                nn=v[['native','n_p10','n_p01','n_p11']].to_numpy()
                z.put('mean_gain_across_phases',pd.Series(zn.mean(1),index=v.index),s,pd.Series(nn.mean(1),index=v.index))
                z.put('phase_spread',pd.Series(zn.std(1),index=v.index),s,pd.Series(nn.std(1),index=v.index))
                z.put('phase_average_interaction',v['z_mean4']-v['n_mean4'],s,v.zoom-v.native)
    z.save('phase')
def representations():
    z=Results()
    for tag,df in available('probe',TAGS+['F0','R1','R2','R3']):
        for (ds,scheme,learn,layer),a in df.groupby(['domain','mode','learn','layer'],sort=False):
            v=a.set_index('uid')
            z.set(tag,ds,scheme+'_'+learn)
            z.put(layer,v.zoom,100,v.native)
    z.save('probe')
def grids():
    z=Results()
    for kind in ['cuts','area','confirm']:
        for tag,df in available(kind):
            for ds,g in df.groupby('domain'):
                m=g.pivot(index='uid',columns='arm')
                for k in ['D1','D0','auc','fixed_D1','center_z','tail_z']:
                    v=m[k]
                    unit='logit' if k.endswith('_z') else 'pp'
                    s=1 if unit=='logit' else 100
                    for mode in ['zn','nz']:
                        z.set(tag,ds,kind+'_'+k+'_'+mode,unit)
                        n='native' if mode=='zn' else 'zoom'
                        prev=None
                        for key in ['rgb','E0','P0','E1','P1','E2','P2','E3','P3','B','U3','D3','U2','D2','U1','D1','U0','D0']:
                            arm=mode+'_'+key
                            if arm not in v:continue
                            z.put(key,v[arm],s,v[n])
                            if prev is not None:
                                a,b=(v[arm],v[prev]) if mode=='zn' else (v[prev],v[arm])
                                z.put('step_'+prev[3:]+'_'+key,a,s,b)
                            prev=arm
                        for name in [a for a in v if a.startswith(mode+'_only') or a.startswith(mode+'_sham')]:
                            ref=n if 'only' in name else ('zoom' if mode=='zn' else 'native')
                            z.put(name[3:],v[name],s,v[ref])
    z.save('cuts')

def panel():
    full=list(available('whole'))
    if len(full)<5:return
    df=pd.concat([g for _,g in full],ignore_index=True)
    meta=rd('cohort').set_index('uid')
    z=Results();logs=[]
    for k in ['D1','D0','D1_5','D1_30','fixed_D1','fixed_D0','auc','fixed_fp','dice','far_recall',
              'far_fpr','mid_D1','far_D1','far_D0','far_mid_D1']:
        m=df.pivot(index='uid',columns=['tag','arm'],values=k)
        n=m.xs('s1',axis=1,level='arm')[TAGS]
        q=m.xs('s1.5',axis=1,level='arm')[TAGS]
        assert n.isna().equals(q.isna()) and (n.isna().sum(axis=1).isin([0,5])).all()
        unit='per1000' if k in ('fixed_fp','far_fpr') else 'pp'
        s=100 if unit=='pp' else 1
        for ds in DM:
            idx=meta.index[(meta.domain==ds)&n.loc[meta.index,TAGS[0]].notna()]
            assert n.loc[idx].notna().all().all()
            if k in ('D0','D1'):assert len(idx)==(74 if ds=='IDRiD' else 59)
            if not len(idx):continue
            a=n.loc[idx];b=q.loc[idx]
            x=b.mean(axis=1);y=a.mean(axis=1)
            z.set('avg',ds,'all',unit);z.put(k,x,s,y)
            if k in ['D1','D0']:
                for uid in idx:
                    changes=b.loc[uid]-a.loc[uid]
                    logs.append(dict(domain=ds,uid=uid,n=int(meta.loc[uid,'n']),metric=k,
                            native=y[uid],zoom=x[uid],change=x[uid]-y[uid],
                            up=int((changes>1e-8).sum()),down=int((changes< -1e-8).sum()),
                            flat=int((abs(changes)<=1e-8).sum()),**changes.to_dict()))
                for group,keep in [('min5',meta.loc[idx,'n']>=5),('allpoints',meta.loc[idx,'n']>0)]:
                    z.set('avg',ds,group,unit)
                    if group=='min5':z.put(k,x[keep],s,y[keep])
                    else:
                        count=meta.loc[x.index,'n']
                        numer=np.asarray(count*s*(x-y),np.float32)
                        w=weights(len(idx))
                        ci=np.quantile((w@numer)/(w@count.to_numpy(dtype='f')),[.025,.975])
                        z.rows.append(dict(**z.pre,metric=k,images=len(idx),left=np.average(x,weights=count)*s,
                              right=np.average(y,weights=count)*s,mean=np.average(x-y,weights=count)*s,lo=ci[0],hi=ci[1]))
                z.set('avg',ds,'equal_recipe',unit)
                delta=b-a
                z.put(k,.5*(delta[['I27','I28','I29']].mean(axis=1)+delta[['M27','M28']].mean(axis=1)),s)
            if k in ('D1','D0','auc'):
                z.set('avg',ds,'median_weight',unit)
                z.put(k,(b-a).median(axis=1),s)
                if ds=='MAPLES':
                    dense=meta.loc[idx,'scale_px']>1.3
                    for label,keep in [('dense',dense),('sparse',~dense)]:
                        z.set('avg',ds,label+'_min5',unit)
                        use=keep&(meta.loc[idx,'n']>=5)
                        z.put(k,x[use],s,y[use])
        if k=='D1':
            for ds in DM:
                idx=meta.index[(meta.domain==ds)&(meta.n>0)]
                z.set('avg',ds,'same_images','pp')
                delta=(q-n).mean(axis=1).loc[idx]
                for other in ['mid_D1','far_D1','D0','fixed_D1']:
                    v=df.pivot(index='uid',columns=['tag','arm'],values=other).loc[idx]
                    y=(v.xs('s1.5',level='arm',axis=1)-v.xs('s1',level='arm',axis=1)).mean(axis=1)
                    z.put('D1-minus-'+other,delta,s,y)
    z.save('panel')
    pd.DataFrame(logs).to_csv(DATA/'panel.csv',encoding='utf-8-sig',index=False)

if __name__=='__main__':
    total();tails();real();phase();representations();grids();panel()
