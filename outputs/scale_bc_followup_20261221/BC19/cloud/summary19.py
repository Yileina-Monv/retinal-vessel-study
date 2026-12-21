"""Paired, unweighted photo estimates with joint resampling over the frozen photo roster."""
from bench import *
from h2lib import DOMAINS
import argparse
from scipy.stats import spearmanr
RATES=['D1','D0','D1_5','D1_30','fixed_D1','auc','site_D1','site_D0']
VALS=RATES+['peak_z','tail_z','center_z','margin','site_margin','fixed_fp']
CATS=['domain','uid','tag']
def raw(key,tag):
    d=getdata(key,tag)
    testscores(d)
    assert len(d)==len(d.drop_duplicates(['uid','arm']))
    assert d.uid.nunique()==(115 if key in ['green19','positive','residual'] else 121)
    d['margin']=d.peak_z-d.tail_z
    d['site_margin']=d.site_peak_z-d.tail_z
    return d
def wide(d,metric):
    v=d.pivot(index=CATS,columns='arm',values=metric)
    assert not (v.isna().any(axis=1)&v.notna().any(axis=1)).any()
    v=v.dropna()
    assert np.isfinite(v.to_numpy()).all()
    return v
def publish(block,prefix,metric,values,extras=None):
    q=pd.DataFrame(values)
    assert q.index.names==CATS and q.index.is_unique and np.isfinite(q.to_numpy()).all()
    pp=metric in RATES or metric in ['D1_min5','D1_vote','D1_cross','site_cross','D1_votes','D1_n5','D1_fixed_reference']
    unit,factor=('per_mille',1) if metric=='fixed_fp' else (('pp',100) if pp else ('logit',1))
    rec=q.reset_index()
    nt=rec.tag.nunique()
    assert nt in [2,5] and rec.groupby(['domain','uid']).size().eq(nt).all()
    mixed=rec.groupby(['domain','uid'],sort=True)[q.columns].mean().reset_index()
    mixed['tag']='avg'+str(nt)
    for (tag,domain),g in pd.concat([rec,mixed],ignore_index=True).groupby(['tag','domain']):
        if len(g)<10:continue
        b=g.set_index('uid')
        for k in q:row(block,tag,domain,metric,k,b[k],unit,factor)
    if extras is not None:extras.append(rec)
def dump(key,agg,photo,focus,cols):
    da=pd.DataFrame(agg)
    assert da.images.min()>=10 and not da.duplicated(['domain','tag','series','metric']).any()
    assert da['mean'].between(da.loo_min-1e-5,da.loo_max+1e-5).all()
    write(da,SUM/(key+'.csv'))
    if len(photo):write(pd.concat(photo,ignore_index=True),RAW/(key+'_paired.csv'))
    show=da[da.series.isin(focus)&da.metric.isin(cols)]
    print(key,da.shape,show[['domain','tag','series','metric','images','mean','lo','hi','pos','tie','neg']].round(3).to_string(index=False),flush=True)
def agreement(key,g,changes):
    out=[];details=[]
    for dom in DOMAINS:
        hold={}
        for label,z,expected in changes:
            q=z.loc[dom].unstack('tag')
            assert q.columns.size==5 and not q.isna().any().any()
            signed=q*expected
            good=(signed>1e-9).sum(axis=1)
            bad=(signed< -1e-9).sum(axis=1)
            hold[label]=good
            details.append(pd.DataFrame(dict(uid=good.index,domain=dom,comparison=label,
                            agree=good.values,opposite=bad.values,tie=5-good.values-bad.values)))
            for name,values in [('all5',good==5),('three_or_more',good>=3),('opposite5',bad==5),
                               ('tie5',(good+bad)==0),('both_signs',(good>0)&(bad>0))]:
                row(out,'votes5',dom,label,name,values.astype(float),'%',100)
        q=pd.DataFrame(hold)
        for name,values in [('all5',(q==5).all(axis=1)),('three_or_more',(q>=3).all(axis=1))]:
            row(out,'votes5',dom,'joint',name,values.astype(float),'%',100)
    write(pd.concat(details),RAW/(key+'_agreement.csv'))
    write(pd.DataFrame(out),SUM/(key+'_agreement.csv'))
def cutoff(tag,sc):
    # Exact two-factor accounting. Crossed cutoffs do not maintain the FP budget.
    records=[]
    for uid,g in sc.groupby('uid'):
        q=g.set_index('arm')
        with np.load(ARCH/'scales'/tag/(uid+'.npz')) as z:
            peaks=dict(zip(z['arms'],z['targets'][:,1]))
            pts=z['pick']
        for target,indices in [('D1_cross',np.arange(len(peaks['n']))),('site_cross',pts)]:
            if not len(indices):continue
            for a,b in [('n','z'),('z','h')]:
                def event(k,j):
                    return peaks[k][indices]>float(q.at[j,'cut'])
                left=event(a,a);right=event(b,b)
                m00,m01,m10,m11=map(np.mean,[left,event(a,b),event(b,a),right])
                col='D1' if target=='D1_cross' else 'site_D1'
                assert abs(m00-q.at[a,col])<1e-10 and abs(m11-q.at[b,col])<1e-10
                item=dict(tag=tag,uid=uid,domain=g.domain.iloc[0],axis=target,step=a+b,net=m11-m00,
                          target=.5*((m10-m00)+(m11-m01)),cut=.5*((m01-m00)+(m11-m10)),
                          target_only=m10-m00,cut_only=m01-m00,both=float(np.mean(left&right)),
                          won=float(np.mean(~left&right)),lost=float(np.mean(left&~right)),neither=float(np.mean(~left&~right)))
                assert abs(item['target']+item['cut']-item['net'])<1e-9
                assert abs(item['won']-item['lost']-item['net'])<1e-9
                records.append(item)
    return pd.DataFrame(records)
def scales():
    d=pd.concat([raw('scales',tag) for tag in ALL],ignore_index=True)
    out=[];photos=[]
    for met in VALS+['D1_min5']:
        q=wide(d[d.n>=5] if met=='D1_min5' else d,'D1' if met=='D1_min5' else met)
        v=dict(n=q.n,z=q.z,h=q.h,nz=q.z-q.n,zh=q.h-q.z,nh=q.h-q.n)
        publish(out,'scales',met,v,photos if met=='D1' else None)
        if met=='D1':agreement('scales',q,[('nz',v['nz'],1),('zh',v['zh'],-1)])
    crossed=pd.concat([cutoff(tag,d[d.tag==tag]) for tag in ALL],ignore_index=True)
    write(crossed,RAW/'crossed_cutoff.csv')
    for axis,g in crossed.groupby('axis'):
        for step,u in g.groupby('step'):
            v=u.set_index(CATS).drop(columns=['step','axis'])
            publish(out,'scales',axis,{step+'_'+k:v[k] for k in v})
    dump('scales',out,photos,['D1'],['nz','zh'])
def green():
    data=pd.concat([raw('green19',tag) for tag in TAGS],ignore_index=True)
    out=[];photo=[]
    for metric in VALS:
        q=wide(data,metric)
        v=q.to_dict('series')
        for a,b in [('n','z'),('z','h')]:
            gain={k:q[b+'_'+k]-q[a+'_'+k] for k in ['orig','remove','only','erase']}
            temp={**gain,'withdraw':gain['orig']-gain['remove'],'reinstate':gain['only']-gain['erase'],
                'green':gain['orig']-gain['erase'],'avg_E3':.5*(gain['orig']-gain['remove']+gain['only']-gain['erase'])}
            v.update({a+b+'_'+k:w for k,w in temp.items()})
        for arm in ['response','permuted','whole']:
            v['rescue_'+arm]=q['h_'+arm]-q.h_orig
            v['suppress_'+arm]=q.z_orig-q['z_'+arm]
            v['both_'+arm]=.5*(v['rescue_'+arm]+v['suppress_'+arm])
        for arm in ['rescue','suppress','both']:
            v[arm+'_specific']=v[arm+'_response']-v[arm+'_permuted']
        for c in STEPS:
            v[c+'_effect_out']=q[c+'_orig']-q[c+'_remove']
            v[c+'_effect_in']=q[c+'_only']-q[c+'_erase']
        publish(out,'green19',metric,v,photo if metric=='site_D1' else None)
    dump('green19',out,photo,['site_D1'],['nz_withdraw','nz_reinstate','zh_withdraw','zh_reinstate','rescue_response','suppress_response','rescue_specific','suppress_specific'])
def grid():
    full=pd.concat([raw('h2',t) for t in TAGS],ignore_index=True)
    keep=full[full.arm.isin(['S0','S7','D0','D7'])]
    d=pd.concat([keep,*[raw('baseline',t) for t in ALL[2:]]],ignore_index=True)
    out=[];photo=[]
    for met in VALS+['D1_min5']:
        q=wide(d[d.n>=5] if met=='D1_min5' else d,'D1' if met=='D1_min5' else met)
        s=q.S7-q.S0;f=q.D7-q.D0
        publish(out,'h2',met,dict(S0=q.S0,S1=q.S7,D0=q.D0,D1=q.D7,sparse=s,dense=f,gap=f-s),photo if met=='D1' else None)
        if met=='D1':agreement('h2',q,[('sparse',s,-1),('dense',f,1),('gap',f-s,1)])
    dump('h2',out,photo,['D1'],['sparse','dense','gap'])
    out=[];photo=[];out2=[];p2=[]
    names=['E3','B','U2']
    for met in VALS+['D1_min5']:
        q=wide(full[full.n>=5] if met=='D1_min5' else full,'D1' if met=='D1_min5' else met)
        v={};w={};effects={}
        for k in ['S','D']:
            a=q[[k+str(i) for i in range(8)]]
            effects[k]=decomp(a,[1,2,4],names)
            v.update(a.to_dict('series'))
            v[k+'_net']=a.iloc[:,7]-a.iloc[:,0]
            for j,n in enumerate(names):
                b=1<<j
                v[k+'_'+n]=effects[k][n]
                v[k+'_'+n+'_only']=a.iloc[:,b]-a.iloc[:,0]
                v[k+'_'+n+'_last']=a.iloc[:,7]-a.iloc[:,7-b]
                for i in range(8):
                    if not i&b:v[k+'_'+n+'_at'+str(i)]=a.iloc[:,i+b]-a.iloc[:,i]
            v[k+'_pool']=a.iloc[:,3]-a.iloc[:,0]
            v[k+'_pool_last']=a.iloc[:,7]-a.iloc[:,4]
            v[k+'_pool_up']=v[k+'_pool_last']-v[k+'_pool']
            w[k+'0']=a.iloc[:,0];w[k+'1']=a.iloc[:,7];w[k+'_orig']=v[k+'_net']
            for group in ['target','control','all']:
                off=q[k+group+'0'];on=q[k+group+'1']
                w[k+group+'0']=off;w[k+group+'1']=on
                w[k+'_'+group]=on-off
                w[k+'_'+group+'_shift0']=off-a.iloc[:,0]
                w[k+'_'+group+'_shift1']=on-a.iloc[:,7]
        v['gap']=v['D_net']-v['S_net']
        for name in names:
            for suffix in ['','_only','_last']:
                v['gap_'+name+suffix]=v['D_'+name+suffix]-v['S_'+name+suffix]
        for label in ['pool','pool_last','pool_up']:v['gap_'+label]=v['D_'+label]-v['S_'+label]
        np.testing.assert_allclose(sum(v['gap_'+name] for name in names),v['gap'],atol=1e-8)
        w['gap']=v['gap']
        for g in ['target','control','all']:
            w['rescue_'+g]=w['S_'+g]-w['S_orig']
            w['suppress_'+g]=w['D_orig']-w['D_'+g]
            w['both_'+g]=.5*(w['rescue_'+g]+w['suppress_'+g])
            w['after_'+g]=w['D_'+g]-w['S_'+g]
            np.testing.assert_allclose(w['after_'+g],w['gap']-2*w['both_'+g],atol=1e-8)
        for name in ['rescue','suppress','both']:
            w[name+'_specific']=w[name+'_target']-w[name+'_control']
        publish(out,'paths',met,v,photo if met=='D1' else None)
        publish(out2,'channel',met,w,p2 if met=='D1' else None)
    dump('paths',out,photo,['D1'],['gap','gap_E3','gap_B','gap_U2'])
    dump('channel',out2,p2,['D1'],['rescue_target','suppress_target','rescue_specific','suppress_specific'])
if __name__=='__main__':
    for mode in sys.argv[1:]:
        assert mode in ['scales','green','grid']
        globals()[mode]()
        print(stamp(),'SUMMARY DONE',mode,flush=True)