"""Shared 3x-grid H2 operators. Context S controls every other pitch at 3, D at 2."""
from bench import *
from lattice import encode,decode,pack,merge,block,run_grid
PITCH={'S':3,'D':2}
STEP={0:3,1:2}
OTHER={'S':'D','D':'S'}
DOMAINS=('IDRiD','MAPLES')
def paths(m,t,check=False):
    x=up(t,3.)
    out={}
    for k,p in PITCH.items():
        # E0–E2 are unaffected by H2. Reuse them without any resampling.
        full=encode(m,x,p,p)
        out[k,int(p==2)]=full
        shared=full[1][:3]
        q=5-p
        a=merge(F.max_pool2d(pack(shared[-1],q),2),q)
        a=block(a,m.encoders[3],p,True)
        assert a.shape[1]==256
        b=merge(F.max_pool2d(pack(a,p),2),p)
        b=block(b,m.encoders[4],p,True)
        out[k,int(q==2)]=b,[*shared,a]
        if check:
            ref=encode(m,x,p,p,True,{'H2':q})
            assert all(torch.equal(u,v) for u,v in zip([ref[0],*ref[1]],[b,*shared,a]))
            assert all(torch.equal(u,v) for u,v in zip(out[k,0][1][:3],out[k,1][1][:3]))
    return out
def change(m,state,k,bit,f=None):
    p=PITCH[k]
    b,skip=state
    return decode(m,(b,skip if f is None else [*skip[:3],f]),p,p,True,{'H2':STEP[bit]})
def e3(states,k,b):
    return states[k,b][1][3]
def crossfit(ds):
    return DOMAINS[1-DOMAINS.index(ds)]