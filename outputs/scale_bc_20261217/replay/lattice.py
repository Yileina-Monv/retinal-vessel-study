"""Scale as a choice of neighbourhood on one common lattice at exactly 3:2.

Start with one 3x bilinear grid. Extracting every third point along each axis
makes nine phase views at 1x pitch. Every second gives four at 1.5x pitch.
Reindexing is bijective. No intermediate is resized and all conditions visit
the same total number of sites. Mixed conditions are diagnostic interventions.
"""
from common import *
from real import sites,read_center
from context import make
from itertools import product
import argparse
SIZE=160

def pack(x,p):
    b,c,h,w=x.shape
    assert h%p==w%p==0
    return x.view(b,c,h//p,p,w//p,p).permute(0,3,5,1,2,4).reshape(b*p*p,c,h//p,w//p)
def merge(x,p):
    b,c,h,w=x.shape
    return x.view(b//(p*p),p,p,c,h,w).permute(0,3,4,1,5,2).reshape(-1,c,h*p,w*p)
def norm_group(x,gn,p):
    # Normalize across the same lattice, including phases. Permutation does not
    # change the set of positions included in any group.
    b,c,h,w=x.shape
    z=x.view(-1,p*p,c,h,w).transpose(1,2).contiguous()
    return gn(z).transpose(1,2).reshape(b,c,h,w)
def block(x,l,p,tied):
    v=pack(x,p)
    if not tied:return merge(l(v),p)
    for i in (0,3):
        v=F.relu(norm_group(l[i](v),l[i+1],p))
    return merge(v,p)
def encode(m,x,enc,hop,tied=True,details=None):
    # Each matched down/up interface uses the same pitch in both directions.
    skips=[];q=details or {}
    for i,op in enumerate(m.encoders):
        x=block(x,op,q.get('E'+str(i),enc),tied)
        if i<4:
            skips.append(x)
            j=q.get('H'+str(i),hop)
            x=merge(F.max_pool2d(pack(x,j),2),j)
    return x,skips

def decode(m,state,hop,dec,tied=True,details=None):
    x,skips=state
    q=details or {}
    for j,i in enumerate((3,2,1,0)):
        h=q.get('H'+str(i),hop)
        up=merge(m.ups[j](pack(x,h)),h)
        x=block(torch.cat((up,skips[i]),1),m.decoders[j],q.get('D'+str(i),dec),tied)
    return m.head(x)

def run_grid(m,x,enc,hop,dec,tied=True,details=None):
    return decode(m,encode(m,x,enc,hop,tied,details),hop,dec,tied,details)

def factorial(m,x):
    for e,h in product([3,2],repeat=2):
        state=encode(m,x,e,h)
        for d in [3,2]:
            yield f'G{e}{h}{d}',decode(m,state,h,d)
        del state

def values(z,c,big=True):
    s=z.shape[-1]//SIZE
    if big:
        return torch.stack([read_center(F.avg_pool2d(y.float(),s),c)
                            for y in [z,z.float().sigmoid()]],1)
    return torch.stack([read_center(y,(c+.5)*(z.shape[-1]/SIZE)-.5) for y in [z,z.float().sigmoid()]],1)
def validate(m,t,x,c):
    assert torch.equal(merge(pack(x,3),3),x)
    assert torch.equal(merge(pack(x,2),2),x)
    direct_error=[]
    # 3x bilinear at phase (1,1) coincides with the native pixel centres.
    assert (x[:,:,1::3,1::3]-t).abs().max()<.0002
    for p in (3,2):
        y=run_grid(m,x,p,p,p,False)
        ref=merge(m(pack(x,p)),p)
        err=(ref.float()-y.float()).abs()
        assert float(err.max())<.04 and float(err.mean())<.0005
        direct_error.append([float(err.max()),float(err.mean())])
    print('lattice roundtrip and direct all-phase logits',direct_error,flush=True)
def conditions(m,t,c,extended=False,verify=False):
    x=up(t,3.)
    if verify:validate(m,t,x,c)
    yield 'native',values(m(t),c,False)
    yield 'zoom',values(m(up(t,1.5)),c,False)
    # Same endpoint lattice but unmodified, independent GN on every phase.
    for p in (3,2):
        yield 'sep'+str(p),values(merge(m(pack(x,p)),p),c)
    for key,y in factorial(m,x):
        yield key,values(y,c)
    if extended:
        for base,other in [(3,2),(2,3)]:
            for k,keys in {'early':['E0','E1'],'deep':['E2','E3','E4'],'hop0':['H0'],
                           'hop1':['H1'],'hop2':['H2'],'hop3':['H3'],'tail':['D0','D1']}.items():
                yield str(base)+'_'+k,values(run_grid(m,x,base,base,base,details=dict.fromkeys(keys,other)),c)
@torch.inference_mode()
def run(tag,smoke=False,extended=False):
    m=model(tag)
    begin=time.monotonic();rows=[]
    jobs=list(sites('near').items())
    if smoke:jobs=jobs[:3]
    for j,(uid,pts) in enumerate(jobs,1):
        x=norm(rgb(uid))
        ls=pts[:4]
        for neg in [False,True]:
            # 480-square lattice, at most two independent source tiles per batch.
            for i in range(0,len(ls),2):
                chunk=ls[i:i+2]
                t,c,_=make(x,chunk,neg,SIZE)
                with torch.autocast('cuda',dtype=torch.float16):
                    out=dict(conditions(m,t,c,extended,verify=j==1 and not i and not neg))
                vals=torch.stack(list(out.values()),1).cpu().numpy()
                assert np.isfinite(vals).all()
                for p,arr in zip(chunk,vals):
                    for arm,(z,pp) in zip(out,arr):
                        rows.append(dict(tag=tag,uid=uid,domain=p['domain'],site=p['site'],
                                    site_type='b' if neg else 't',arm=arm,z=z,p=pp))
        if j in (1,len(jobs)) or j%20==0:status(begin,j,len(jobs),'lattice',tag)
    if smoke:print('lattice checked',len(rows))
    else:table(DATA/('lattice'+('_extra' if extended else '')+f'_{tag}.csv'),rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--extra',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    for tag in args.tags:run(tag,args.smoke,args.extra)
