"""Analysis helpers for this continuation. Original PR code is left intact."""
import sys,os,datetime,hashlib,json,math,itertools,time
from pathlib import Path
TOP=Path(__file__).resolve().parent
ROOT=TOP.parent if (TOP.parent/'available219').is_dir() else TOP/'PR26'
LAB=ROOT/'available219/replay'
META=TOP/'continuation'
SUM=META/'summary'
RAW=META/'evidence'
for f in (SUM,RAW):f.mkdir(parents=True,exist_ok=True)
assert (META/'READY').exists() and __debug__
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(LAB))
import numpy as np, pandas as pd
from common import model,cohort,Ref,DATA,CACHE,table,rgb,norm,up,status,torch,F,NORM,UNet,CONFIG,local_scores,rate,all_scores
from stats import describe
assert torch.cuda.get_device_name(0) in ('L4','NVIDIA L4','NVIDIA GeForce RTX 5080') and torch.cuda.device_count()==1
TAGS=['I27','M27']
ROSTER=[r for r in cohort() if r['n']]
assert len(ROSTER)==121
def csvread(f):
    return pd.read_csv(f,encoding='utf-8-sig',dtype={'uid':str},float_precision='round_trip')
def read(n):
    return csvread(DATA/(n+'.csv'))
def write(df,p):
    f=p.with_suffix('.pending')
    df.to_csv(f,index=False,encoding='utf-8-sig')
    f.replace(p)
def save_audit(stage,**info):
    (SUM/(stage+'_audit.json')).write_text(json.dumps(info,indent=2,allow_nan=False,default=float))
    print('audit',stage,info,flush=True)
def fact(bits):
    # Enumerate every order independently of the PR's closed form.
    n=len(bits)
    mat=np.zeros((sum(bits)+1,n))
    for seq in itertools.permutations(range(n)):
        prev=0
        for j in seq:
            mat[prev,j]-=1
            prev+=bits[j]
            mat[prev,j]+=1
    result=mat/math.factorial(n)
    assert np.max(np.abs(result.sum(axis=1)-np.r_[-1,np.zeros(sum(bits)-1),1]))<1e-12
    return result
def decomp(v,bits,names):
    z=pd.DataFrame(v.to_numpy(dtype=float)@fact(bits),index=v.index,columns=names)
    np.testing.assert_allclose(z.sum(axis=1),v.iloc[:,-1]-v.iloc[:,0],rtol=0,atol=1e-8)
    return z
def row(D,tag,domain,series,metric,values,unit='pp',factor=100):
    assert values.index.is_unique and len(values)>0 and np.isfinite(values.to_numpy()).all()
    D.append(dict(tag=tag,domain=domain,series=series,metric=metric,unit=unit,**describe(values.sort_index()*factor)))
def testscores(t):
    assert (t.used_fp*1000<=t.ring*15).all()
    assert ((t.D1>=t.D0-1e-10)&(t.D1>=0)&(t.D1<=1)).all()
    assert (t.n>0).all() and np.isfinite(t[['D1','D0','cut','auc']].values).all()
    assert ((t.D1*t.n).round()-t.D1*t.n).abs().max()<1e-8
def fresh_log(p):
    if p.is_file():return json.loads(p.read_text())
def cache_rows(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,default=float))
    tmp.replace(p)
def combined(name,groups,series,columns):
    u=pd.concat(groups,ignore_index=True)
    write(u,SUM/(name+'.csv'))
    print(u[u.series.isin(series)&u.metric.isin(columns)][['tag','domain','series','metric','images','mean','lo','hi']].round(4).to_string(index=False),flush=True)
