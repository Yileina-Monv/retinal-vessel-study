"""Photo is the resampling unit. Same valid image and weight within each contrast."""
import numpy as np,pandas as pd,hashlib,zipfile,io,json,functools,sys,os,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
FIRST=['I27','M27']
CHECK=['I28','I29','M28']
TAGS20=FIRST+CHECK
def sha(b):return hashlib.sha256(b).hexdigest()
def pack20(paths,root,name):
    zf=BASE/('BC20_'+name+'.zip')
    with zipfile.ZipFile(zf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        rows=[]
        for f in sorted(set(paths)):
            k=f.relative_to(root).as_posix()
            b=f.read_bytes()
            rows.append(sha(b)+'  '+k+'\n')
            z.writestr(k,b)
        z.writestr('SHA256SUMS.txt',''.join(rows))
    with zipfile.ZipFile(zf) as z:check20(z)
    print(zf.name,zf.stat().st_size,sha(zf.read_bytes()),flush=True)
    return zf
def check20(z):
    d={a[66:]:a[:64] for a in z.read('SHA256SUMS.txt').decode().splitlines()}
    assert len(z.namelist())==len(d)+1 and set(z.namelist())==set(d)|{'SHA256SUMS.txt'}
    for k,v in d.items():assert sha(z.read(k))==v,k
def frame20(path):return pd.read_csv(path,dtype={'uid':str},float_precision='round_trip',encoding='utf-8-sig')
def save20(d,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.pending')
    d.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(path)
@functools.lru_cache(maxsize=32)
def draws20(n):
    rng=np.random.default_rng(20261217+n)
    a=rng.integers(0,n,size=(20000,n))
    w=np.zeros((20000,n),np.float64)
    np.add.at(w,(np.arange(len(w))[:,None],a),1./n)
    return w
def describe20(data,labels,extra,scale=100):
    # Each column has its own set of nonmissing photos. Bootstrap joint rows of these columns.
    X=data[labels].to_numpy(float)*scale
    W=np.isfinite(X)
    uniq,ids=np.unique(W.T,axis=0,return_inverse=True)
    ids=ids.ravel()
    result=[]
    for idx,mask in enumerate(uniq):
        jj=np.flatnonzero(ids==idx)
        n=int(sum(mask))
        if n>0:
            a=X[mask][:,jj]
            p=a.mean(0)
            median=np.median(a,axis=0)
            if n>1:
                lo,hi=np.quantile(draws20(n)@a,[.025,.975],axis=0)
            else:lo=hi=np.repeat(np.nan,len(jj))
            plus=(a>1.e-8).sum(0);minus=(a< -1.e-8).sum(0)
        for j,k in enumerate(jj):
            v=dict(mean=p[j],lo=lo[j],hi=hi[j],median=median[j],pos=plus[j],neg=minus[j],ties=n-plus[j]-minus[j]) if n else dict(mean=np.nan,lo=np.nan,hi=np.nan,median=np.nan,pos=0,neg=0,ties=0)
            result.append(dict(**extra,metric=labels[k],images=n,total=len(data),**v))
    return result
def aggregate20(d,levels,labels,raw=(),alltags=True):
    out=[]
    assert not d.duplicated(levels+['domain','uid','tag']).any()
    for kk,u in d.groupby(levels+['domain'],sort=True):
        if not isinstance(kk,tuple):kk=(kk,)
        const=dict(zip(levels+['domain'],kk))
        choices={'avg5':TAGS20,'first2':FIRST,'check3':CHECK}
        if alltags:choices.update({k:[k] for k in TAGS20})
        for key,tags in choices.items():
            g=u[u.tag.isin(tags)]
            if g.empty or set(g.tag)!=set(tags):continue
            table=g.groupby('uid',sort=True)[labels].mean()
            if len(tags)>1:assert g.groupby('uid').size().eq(len(tags)).all()
            for mult,unit,cols in [(100,'pp',[k for k in labels if k not in raw]),(1,'raw',[k for k in labels if k in raw])]:
                if cols:out+=describe20(table,cols,dict(**const,weight=key,unit=unit),mult)
    return pd.DataFrame(out)
def line20(t,cols,conditions=(),prefix=''):
    out=[]
    for c in cols:
        a=t[t.metric.eq(c)]
        if len(a)==0:continue
        parts=[]
        for r in a.sort_values('domain').itertuples():
            parts.append(f'{r.mean:+.2f} [{r.lo:.2f},{r.hi:.2f}] {r.images}/{r.total} ({r.pos}/{r.neg})')
        out.append(prefix+c+'  '+' | '.join(parts))
    return '\n'.join(out)
def mm20(x):return float(np.mean(x)) if len(x) else np.nan
def log20(a):
    p=np.clip(np.asarray(a,dtype=np.float64),1.e-6,1.-1.e-6)
    return np.log(p)-np.log1p(-p)
def match20(lost,miss,margin,cal):
    from scipy.optimize import linear_sum_assignment
    i,j=np.flatnonzero(lost),np.flatnonzero(miss)
    if len(i)*len(j)==0:return i[:0],j[:0]
    cost=np.abs(margin[i,None]-margin[j][None,:])
    a,b=linear_sum_assignment(np.where(cost<=cal,cost,1.e6))
    keep=cost[a,b]<=cal
    return i[a[keep]],j[b[keep]]
def paired20(z,h,swap,reverse):
    L=z&~h;M=~z&~h;S=z&h;N=~z&h
    assert np.all(sum(m.astype(int) for m in [L,M,S,N])==1)
    h0=swap&~h
    drop=h&~swap
    rescue=L&swap
    other=M&swap
    reverse_loss=z&~reverse
    assert np.array_equal(rescue|other,h0)
    out={'net':mm20(swap)-mm20(h),'harm_z':mm20(z)-mm20(reverse),
         'on_l':mm20(rescue),'on_m':mm20(other),'on_s':mm20(drop&S),'on_n':mm20(drop&N),'on_hits':mm20(drop),
         'rel_l':mm20(swap[L]),'rel_m':mm20(swap[M]),'rel_s':mm20(~swap[S]),'rel_n':mm20(~swap[N]),
         'back_l':mm20(~reverse[L]),'both_l':mm20((~reverse&swap)[L]),'both_all':mm20(~reverse&rescue),
         'z_lose_stable':mm20(reverse_loss&S),'z_lose_l':mm20(reverse_loss&L),'z_gain':mm20(~z&reverse)}
    assert abs(out['net']-(out['on_l']+out['on_m']-out['on_hits']))<1e-10
    assert abs(out['harm_z']-(out['z_lose_stable']+out['z_lose_l']-out['z_gain']))<1e-10
    return out
