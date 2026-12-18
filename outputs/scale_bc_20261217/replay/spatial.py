"""Post-hoc output test motivated by the central peak and lower flanks.

Hold low- or high-pass component fixed and reverse the intervention. There are
no monotonic calibrations or labels fitted for this contrast. Composite scores
may lie outside [0,1]; only rank-based scores are measured.
"""
from common import *
from precision import exactpath
from stats import rd,Results
import argparse
def test(tag):
    rows=[];start=time.monotonic()
    for i,row in enumerate([x for x in cohort() if x['n']],1):
        uid=row['uid'];r=Ref(row)
        with np.load(exactpath(tag,uid)) as file:
            assert file['s1'].dtype==np.float32
            pn,pz=file['s1'],file['s1.5']
        def get(x):return x[tuple(r.cross.transpose(2,0,1))],x[r.neg]
        def reduce(x):
            c,b=get(x)
            return np.concatenate([c.ravel(),b]).astype('float64')
        for space,a,b in [('prob',pn,pz),('logit',logit(pn),logit(pz))]:
            n=reduce(a);z=reduce(b)
            for sigma in (.75,1.5,3.):
                ln=reduce(cv2.GaussianBlur(a,(0,0),sigma));lz=reduce(cv2.GaussianBlur(b,(0,0),sigma))
                hn=n-ln;hz=z-lz
                assert np.allclose(n,ln+hn) and np.allclose(z,lz+hz)
                for k,score in [('n',n),('z',z),('low_n',ln),('low_z',lz),('low_n_high_z',ln+hz),
                                ('low_z_high_n',lz+hn),('boost_05',n+.5*hn),('boost_10',n+hn),
                                ('boost_20',n+2*hn),('weaken_z',z-.5*hz)]:
                    j=len(r.pos)*5
                    c=np.where(r.ok,score[:j].reshape(-1,5),-1e6)
                    bg=score[j:];h=threshold(bg,row['ring'])
                    rows.append(dict(uid=uid,tag=tag,domain=row['domain'],space=space,sigma=sigma,arm=k,
                                     D1=rate(c.max(1)>h),D0=rate(c[:,0]>h),auc=auc(c[:,0],bg)))
        if i in [1,50,100,133]:print('spatial',tag,i,round(time.monotonic()-start,1),flush=True)
    table(DATA/f'spatial_{tag}.csv',rows)
def summarize(tags):
    out=Results()
    for tag in tags:
        for (ds,space,sigma),g in rd('spatial_'+tag).groupby(['domain','space','sigma']):
            for k in ['D1','D0','auc']:
                v=g.pivot(index='uid',columns='arm',values=k)
                out.set(tag,ds,f'{k}_{space}_{sigma:g}')
                out.put('total',v.z,100,v.n)
                out.put('low_only',v.low_z,100,v.low_n)
                out.put('low_change',v.low_z_high_n,100,v.n)
                out.put('high_change',v.low_n_high_z,100,v.n)
                out.put('low_average',.5*(v.low_z_high_n-v.n+v.z-v.low_n_high_z),100)
                out.put('high_average',.5*(v.low_n_high_z-v.n+v.z-v.low_z_high_n),100)
                for arm in ['boost_05','boost_10','boost_20','low_n']:out.put(arm,v[arm],100,v.n)
                out.put('weaken_z',v.weaken_z,100,v.z)
    out.save('spatial')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    a=ap.parse_args()
    for tag in a.tags:test(tag)
    summarize(a.tags)
