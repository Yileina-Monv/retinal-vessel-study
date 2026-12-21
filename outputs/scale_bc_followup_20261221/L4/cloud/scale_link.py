"""Exploratory correspondence between measured spatial sensitivity and same-point detection."""
from support import *
from scipy.stats import spearmanr
from real import sites
def compare():
    groups=sites('near');rows=[];effects=[];ranks=[]
    for tag in TAGS:
        s=read('sampler_'+tag)
        g=csvread(RAW/f'derivative_{tag}.csv').query("state=='intact'")
        assert len(g)==806*3 and len(s)==121*16
        for uid,ps in groups.items():
            t=s[s.uid==uid].set_index('arm')
            with np.load(CACHE/'sampler'/tag/(uid+'.npz'),allow_pickle=False) as f:
                p=f['pos'];m={tuple(pair):j for j,pair in enumerate(p)}
                select=[m[r['y'],r['x']] for r in ps];arms=f['arms'].tolist()
                assert len(arms)==16 and set(t.index)==set(arms)
                for arm,scale in [('b0_raw_n',1.),('b0_raw_z',1.5),('b0_raw_h',2.25)]:
                    k=arms.index(arm);v=f['targets'][k,1]
                    y=(v>t.loc[arm,'cut']).astype(float)
                    assert abs(y.mean()-t.loc[arm,'D1'])<1e-9
                    for p0,j in zip(ps,select):
                        rows.append(dict(tag=tag,uid=uid,site=p0['site'],domain=p0['domain'],scale=scale,hit=y[j],
                                     ring_D1=t.loc[arm,'D1'],peak=v[j],threshold=t.loc[arm,'cut']))
        p=pd.DataFrame(rows)
        d=p[p.tag==tag].merge(g[['tag','domain','uid','site','scale','gradient_gap','near_3px','fd_small_gap','raw_z']],on=['tag','domain','uid','site','scale'],validate='1:1')
        assert len(d)==806*3
        for ds,a in d.groupby('domain'):
            im=a.groupby(['uid','scale']).mean(numeric_only=True).unstack()
            for label,early,late in [('z-n',1.,1.5),('h-z',1.5,2.25)]:
                v=im.xs(late,axis=1,level=1)-im.xs(early,axis=1,level=1)
                for k in ['hit','ring_D1','near_3px','peak','threshold','gradient_gap','fd_small_gap','raw_z']:
                    unit='logit_per_intensity' if k.endswith('_gap') else 'logit' if k=='raw_z' else 'pp'
                    row(effects,tag,ds,k,label,v[k],unit,100 if unit=='pp' else 1)
                for predictor in ['near_3px','gradient_gap','raw_z']:
                    for outcome in ['hit','ring_D1']:
                        x=v[predictor];y=v[outcome]
                        ranks.append(dict(tag=tag,domain=ds,comparison=label,predictor=predictor,outcome=outcome,
                             images=len(x),positive_predictor=int((x>1e-8).sum()),
                             increased_sensitivity_but_fewer=int(((x>1e-8)&(y< -1e-8)).sum()),
                             increased_sensitivity_and_more=int(((x>1e-8)&(y>1e-8)).sum()),
                             rank_correlation=spearmanr(x,y).statistic))
    write(pd.DataFrame(rows),RAW/'sampling_images_three_scales.csv')
    write(pd.DataFrame(ranks),SUM/'scale_rank.csv')
    combined('scale_link',[pd.DataFrame(effects)],['hit','ring_D1'],['z-n','h-z'])
    save_audit('scale_link',images=115,sites=806,conditions=len(rows),scales=[1.,1.5,2.25],crop_for_gradient=192,window_for_detection=384,exploratory=True)
if __name__=='__main__':compare()