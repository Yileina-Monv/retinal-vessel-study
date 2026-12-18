"""Linear paired-point decoders, strictly disjoint at image level, with cross-corpus transfer."""
import csv,json,hashlib
import numpy as np
import pandas as pd
import argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
DATA=HERE/'data';CACHE=HERE.parent/'.work/scale_bc_20261217'
def split_id(uid):
    return int(hashlib.sha256(('probe-group-20261217/'+uid).encode()).hexdigest()[:12],16)%5

def load(tag):
    folder=CACHE/'layers'/tag
    meta=pd.read_csv(DATA/'cohort.csv')
    seq=[];feats=[];dist=[];layout=None
    for r in meta[meta.n>0].itertuples():
        with np.load(folder/(r.uid+'.npz')) as z:
            current=json.loads(str(z['channels']))
            if layout is None:layout=current
            assert current==layout
            a,b=z['n'],z['z'];n=r.n
            pp=z['pos']
            assert len(pp)==n and (np.diff(pp[:,0]*1021+pp[:,1])>0).all()
            assert a.shape==b.shape==(2*n,sum(layout.values()))
            feats.append(np.stack([a[:n]-a[n:],b[:n]-b[n:]]))
            dist.extend(z['dist'].tolist())
            seq.extend([(r.uid,r.domain,split_id(r.uid),r.n)]*n)
    df=pd.DataFrame(seq,columns=['uid','domain','group','n'])
    df['dist']=dist
    return np.concatenate(feats,1).astype(np.float64),df,layout

def ridge(x,w):
    # Orientation-only pairs plus reversed examples reduce to ridge on signed differences.
    # Feature scales and weights use only fitting images.
    w=w/w.sum()
    scale=np.sqrt((x*x).T@w)
    scale=np.maximum(scale,np.maximum(np.median(scale)*1e-2,1e-5))
    xn=x/scale
    cov=(xn*w[:,None]).T@xn
    cov.flat[::len(cov)+1]+=.5
    return np.linalg.solve(cov,xn.T@w)/scale

def run(tag):
    acts,df,layout=load(tag)
    out=[]
    counts=df.groupby('uid').size().to_numpy()
    begins=np.flatnonzero(df.uid.ne(df.uid.shift()))
    domain=df.domain.to_numpy()
    group=df.group.to_numpy()
    weights=1./df.n.to_numpy()
    flip=np.array([1. if int(hashlib.sha256(('null'+u).encode()).hexdigest()[-1],16)%2==0 else -1. for u in df.uid])
    tests={}
    for d in ('IDRiD','MAPLES'):
        origin=domain==d
        tests[d,'cross']=[(~origin,origin)]
        tests[d,'within']=[(origin&(group!=j),origin&(group==j)) for j in range(5)]
    channel=0
    for layer,nch in layout.items():
        x=acts[:,:,channel:channel+nch];channel+=nch
        for (d,scheme),subsets in tests.items():
            iximg=[i for i in begins if domain[i]==d]
            for learn in (['both','native','zoom','flip'] if scheme=='within' else ['both']):
                margins=np.full((2,len(df)),np.nan)
                for fit,test in subsets:
                    assert not set(df.uid[fit])&set(df.uid[test])
                    use=[0,1] if learn in ('both','flip') else [int(learn=='zoom')]
                    v=x[use][:,fit,:]
                    if learn=='flip':v=v*flip[fit][None,:,None]
                    coef=ridge(v.reshape(-1,nch),np.tile(weights[fit],len(use)))
                    margins[:,test]=x[:,test]@coef
                for i in iximg:
                    n=int(df.n.iloc[i]);z=margins[:,i:i+n]
                    assert np.isfinite(z).all()
                    both=(z>0).astype(float)+.5*(z==0)
                    out.append(dict(tag=tag,domain=d,uid=df.uid.iloc[i],layer=layer,channels=nch,
                               mode=scheme,learn=learn,n=n,native=both[0].mean(),zoom=both[1].mean(),
                               delta=(both[1]-both[0]).mean(),n_margin=z[0].mean(),z_margin=z[1].mean(),
                               mean_dist=df.dist.iloc[i:i+n].mean()))
        print(tag,layer,nch,flush=True)
    result=pd.DataFrame(out)
    assert not result.duplicated(['tag','uid','layer','mode','learn']).any()
    result.to_csv(DATA/f'probe_{tag}.csv',index=False)
    print('probe',result.shape,df.groupby('domain').dist.describe().round(2).to_string())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    for tag in ap.parse_args().tags:run(tag)
