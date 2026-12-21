"""Frozen U-Net on one 4.5x grid. Pitch 3 corresponds to 1.5x, pitch 2 to 2.25x.
No interpolation inside the U-Net. Every original sample of the common lattice is retained on packing."""
from bench import *
from lattice import pack,merge,encode,decode,block,run_grid
from phase20 import tie_offsets,check_tie
from photo20 import pack20
def val(m,t,x,audit):
    assert x.shape[-2:]==(1728,1728)
    # For odd pitch 3 the central phase coincides with the 1.5x pixel centres.
    err=(x[:,:,1::3,1::3]-up(t,1.5)).abs()
    assert err.max()<.002,float(err.max())
    audit['phase3_max']=float(err.max())
    for p in (2,3):
        assert torch.equal(merge(pack(x,p),p),x)
        with torch.autocast('cuda',enabled=False):
            small=x[:,:,:36,:36]
            gn=m.encoders[0][1]
            from lattice import norm_group
            probe=torch.cat([small]*11,1)[:,:32].contiguous()
            y=merge(norm_group(pack(probe,p),gn,p),p)
            torch.testing.assert_close(y,gn(probe),atol=1.e-4,rtol=1.e-4)
        ref=merge(m(pack(x,p)),p)
        other=run_grid(m,x,p,p,p,False)
        diff=(ref.float()-other.float()).abs()
        assert diff.max()<.06 and diff.mean()<.00075,(float(diff.max()),float(diff.mean()))
        audit[f'sep{p}_max']=float(diff.max())
        audit[f'sep{p}_mean']=float(diff.mean())
def branch(m,state,p,q):
    # Alter the matched pair P2,U2 only. Keep the same E0,E1,E2 features.
    if p==q:return state
    early=state[1][:3]
    e3=block(merge(F.max_pool2d(pack(early[-1],q),2),q),m.encoders[3],p,True)
    b=block(merge(F.max_pool2d(pack(e3,p),2),p),m.encoders[4],p,True)
    return b,[*early,e3]
def headu2(m,state,p,q,check):
    b,skip=state
    u3=merge(m.ups[0](pack(b,p)),p)
    d3=block(torch.cat((u3,skip[3]),1),m.decoders[0],p,True)
    z=pack(d3,q)
    y=m.ups[1](z)
    if check:check_tie(m,z,y)
    def finish(t):
        x=block(torch.cat((merge(t,q),skip[2]),1),m.decoders[1],p,True)
        for j,i in [(2,1),(3,0)]:
            u=merge(m.ups[j](pack(x,p)),p)
            x=block(torch.cat((u,skip[i]),1),m.decoders[j],p,True)
        return m.head(x)
    return finish,y
def with_skip(state,feature):return state[0],[*state[1][:3],feature]
def build(tag,row,ls,audit):
    def generator(m,t,check):
        for code in 'zh':yield code+'_orig',back(m(up(t,STEPS[code])),SIDE)
        x=up(t,4.5)
        if check:val(m,t,x,audit)
        for p in [3,2]:
            yield 'sep'+str(p),back(merge(m(pack(x,p)),p),SIDE)
        # Retain only two complete states at once and two much smaller cross-pitch skips.
        primary={}
        for h in [3,2]:
            state=encode(m,x,h,h)
            primary[h]=state
            for d in [3,2]:yield f'G{h}{h}{d}',back(decode(m,state,h,d),SIDE)
            # Same pooling and decoder as the receiving endpoint, other encoder.
            e=5-h
            alternate=encode(m,x,e,h)
            for d in [3,2]:yield f'G{e}{h}{d}',back(decode(m,alternate,h,d),SIDE)
            yield f'enc{h}_skip',back(decode(m,with_skip(state,alternate[1][3]),h,h),SIDE)
            yield f'enc{h}_rest',back(decode(m,with_skip(alternate,state[1][3]),h,h),SIDE)
            del alternate
        for p in [3,2]:
            state=primary[p]
            mixed=with_skip(state,primary[5-p][1][3])
            yield f'swap{p}_skip',back(decode(m,mixed,p,p),SIDE)
            # Exchanging the rest of the network is the opposite endpoint's E3-only exchange.
            for q in [p,5-p]:
                alt=branch(m,state,p,q)
                finish,y=headu2(m,alt,p,q,check)
                if q!=p or check:
                    normal=finish(y)
                    if check:
                        ref=run_grid(m,x,p,p,p,True,{'H2':q})
                        assert torch.equal(ref,normal),(p,q,float((ref-normal).abs().max()))
                        del ref
                    if q!=p:yield f'U{p}{q}',back(normal,SIDE)
                    del normal
                yield f'U{p}{q}_tie',back(finish(tie_offsets(y)),SIDE)
                del finish,y,alt
    return SIDE,generator
def run(tag,smoke=False):
    key='grid20'
    d=execute(tag,key,build,24,store_points=True,smoke=smoke)
    if not smoke:
        folder=ARCH/key/tag
        pack20(list(folder.glob('*.json'))+list(folder.glob('*.npz')),META,key+'_'+tag)
    print(stamp(),'GPU max',round(torch.cuda.max_memory_allocated()/1.e9,2),'GB')
if __name__=='__main__':
    if '--smoke' in sys.argv:run('I27',True)
    for tag in ALL if '--all' in sys.argv else [t for t in sys.argv if t in ALL]:run(tag)
    print(stamp(),'END grid20')
