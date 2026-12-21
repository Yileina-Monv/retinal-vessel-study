"""Ordinary zoom phase changes, undo before readout; zero wraps instrument boundary sensitivity."""
from bench import *
from paired import collect,tail
from photo20 import pack20
SHIFTS=[(0,1),(1,0),(1,1)]
KLIST=(1,4,8,16)
def move(x,dy,dx):
    return x.roll((dy,dx),(-2,-1))
def tie_offsets(x):
    assert x.shape[-1]%2==x.shape[-2]%2==0
    with torch.autocast('cuda',enabled=False):
        return F.avg_pool2d(x.float(),2).repeat_interleave(2,-2).repeat_interleave(2,-1).to(x.dtype)
def check_tie(m,source,raw):
    op=m.ups[1]
    assert op.stride==op.kernel_size==(2,2) and op.output_padding==op.padding==(0,0) and op.groups==1
    with torch.autocast('cuda',enabled=False):
        w=op.weight.float().mean((2,3)).T
        v=F.conv2d(source.float(),w[:,:,None,None],op.bias.float())
        error=(tie_offsets(raw)[:,:,::2,::2].float()-v).abs()
        assert error.mean()<.002 and error.max()<.05,(float(error.mean()),float(error.max()))
def e2_path(m,a,dy,dx):
    v=F.max_pool2d(move(a['E2'],dy,dx),2)
    e3=m.encoders[3](v)
    b=m.encoders[4](F.max_pool2d(e3,2))
    d3=m.decoders[0](torch.cat((m.ups[0](b),e3),1))
    u2=move(m.ups[1](d3),-dy,-dx)
    return tail(m,{**a,'U2':u2},'U2')
def build(tag,row,ls,audit):
    def generator(m,t,check):
        for nm in ['z','h']:
            src=up(t,STEPS[nm])
            a=collect(m,src)
            base=back(a['logit'],SIDE)
            yield nm+'_orig',base
            if check:
                assert torch.equal(a['logit'],m(src))
                assert torch.equal(a['logit'],e2_path(m,a,0,0))
                check_tie(m,a['D3'],a['U2'])
            yield nm+'_tie',back(tail(m,{**a,'U2':tie_offsets(a['U2'])},'U2'),SIDE)
            parts=[base]
            for j,(dy,dx) in enumerate(SHIFTS,1):
                v=back(e2_path(m,a,dy,dx),SIDE)
                yield nm+'_P'+str(j),v
                parts.append(v)
            yield nm+'_Pavg',torch.stack(parts).mean(0)
            del a,parts
            pool=[base]
            for k in KLIST:
                parts=[base]
                for j,(dy,dx) in enumerate(SHIFTS,1):
                    shifted=move(src,k*dy,k*dx)
                    if check:assert torch.equal(move(shifted,-k*dy,-k*dx),src)
                    y=move(m(shifted),-k*dy,-k*dx)
                    v=back(y,SIDE)
                    yield f'{nm}_s{k}_{j}',v
                    parts.append(v)
                if k!=16:pool.extend(parts[1:])
                yield f'{nm}_s{k}_avg',torch.stack(parts).mean(0)
            assert len(pool)==10
            yield nm+'_pool',torch.stack(pool).mean(0)
    return SIDE,generator
def run(tag,smoke=False):
    key='phase20'
    d=execute(tag,key,build,46,store_points=True,smoke=smoke)
    if not smoke:
        folder=ARCH/key/tag
        pack20(list(folder.glob('*.json'))+list(folder.glob('*.npz')),META,key+'_'+tag)
    print(stamp(),'GPU max',round(torch.cuda.max_memory_allocated()/1.e9,2),'GB',flush=True)
if __name__=='__main__':
    if '--smoke' in sys.argv:run('I27',True)
    for tag in ALL if '--all' in sys.argv else [t for t in sys.argv if t in ALL]:run(tag)
    print(stamp(),'END phase20')
