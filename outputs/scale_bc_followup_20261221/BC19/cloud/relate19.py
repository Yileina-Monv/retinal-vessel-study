"""Validation of channel ranking and of the map from a local proxy to a full-ring intervention."""
from summary19 import *
from stats import weights
from scipy.stats import rankdata

def rankcorr(x,y):
    a,b=rankdata(x),rankdata(y)
    if np.ptp(a)==0 or np.ptp(b)==0:return None
    return float(np.corrcoef(a,b)[0,1])

def main():
    out=[];wide_ci=[];raws=[]
    allpairs=csvread(RAW/'channel_paired.csv')
    for tag in TAGS:
        ranking=csvread(SUM/f'channels_{tag}.csv')
        numeric=csvread(RAW/f'scores19_{tag}.csv')
        for test in DOMAINS:
            sub=ranking[ranking.evaluation==test]
            assert len(sub)==256 and not sub.discovery.eq(test).any()
            scores=numeric[numeric.domain==test].copy()
            scores=scores.merge(sub[['channel','set']],on='channel',how='left',validate='m:1')
            assert scores['set'].notna().all()
            v=allpairs[(allpairs.tag==tag)&(allpairs.domain==test)].set_index('uid')
            assert len(v)==(74 if test=='IDRiD' else 47)
            for direction,key in [('rescue','s'),('suppress','d'),('both','score')]:
                pair=scores.groupby(['uid','set'])[key].sum().unstack('set')
                pair['specific']=pair.target-pair.control
                pair['all']=pair.target+pair.control+pair.unselected
                assert len(pair)==(72 if test=='IDRiD' else 43)
                if direction!='both':
                    w=v[direction+'_specific'].sort_index()*100
                    probs=[.05/16,1-.05/16]
                    a,b=np.quantile(weights(len(w))@w.to_numpy('f'),probs)
                    wide_ci.append(dict(tag=tag,domain=test,metric=direction+'_specific',images=len(w),mean=w.mean(),lo_adjusted=a,hi_adjusted=b,
                                family=8,quantile=probs[0]))
                for group in ['target','control','specific','all']:
                    x=pair[group]
                    y=v.loc[x.index,direction+'_'+group]
                    assert y.notna().all()
                    corr=rankcorr(x,y)
                    raws.append(pd.DataFrame(dict(uid=x.index,tag=tag,domain=test,direction=direction,group=group,
                            predicted_logit=x.values,actual_change_pp=y.values*100)))
                    out.append(dict(tag=tag,domain=test,direction=direction,group=group,images=len(x),
                              predicted_logit=x.mean(),actual_change_pp=100*y.mean(),nonzero=int((y.abs()>1e-8).sum()),
                              spearman=corr,unique_observed=y.round(9).nunique()))
    write(pd.concat(raws,ignore_index=True),RAW/'local_to_ring.csv')
    write(pd.DataFrame(out),SUM/'local_to_ring.csv')
    write(pd.DataFrame(wide_ci),SUM/'family.csv')
    print(pd.DataFrame(out).query("group=='specific'")[['tag','domain','direction','images','nonzero','spearman']].round(3).to_string(index=False))
    print(pd.DataFrame(wide_ci).round(4).to_string(index=False))
if __name__=='__main__':main()