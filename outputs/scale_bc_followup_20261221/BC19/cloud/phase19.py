"""Factor the *same* U2 into source location and 2x2 transposed-convolution phase."""
from h2lib import *
from functools import lru_cache
@lru_cache(maxsize=16)
def index(n,route,phase,device):
    assert n%(2*route)==n%(2*phase)==0
    j=torch.arange(n,device=device,dtype=torch.long)
    new=(j//(2*route))*(2*route)+j%route+route*((j//phase)%2)
    def src(k,q):return (k//(2*q))*q+k%q
    assert torch.equal(src(new,route),src(j,route))
    assert torch.equal((new//route)%2,(j//phase)%2)
    if route==phase:assert torch.equal(new,j)
    return new
def switch(z,route,phase):
    assert z.shape[-1]==z.shape[-2]
    ii=index(z.shape[-1],route,phase,z.device)
    return z.index_select(-2,ii).index_select(-1,ii)
def tied(z,q):
    # Sample mean over the four offsets at each fixed source position, no mixing across channels.
    with torch.autocast('cuda',enabled=False):
        elem=pack(z,q)
        b,c,h,w=elem.shape
        avg=elem.float().view(b,c,h//2,2,w//2,2).mean((3,5),keepdim=True)
        return merge(avg.to(elem.dtype).expand(b,c,h//2,2,w//2,2).reshape(b,c,h,w),q)
def through_d3(m,state,p):
    x,skip=state
    u=merge(m.ups[0](pack(x,p)),p)
    return block(torch.cat((u,skip[3]),1),m.decoders[0],p,True)
def remaining(m,v,state,p):
    skip=state[1]
    x=block(torch.cat((v,skip[2]),1),m.decoders[1],p,True)
    for j,i in [(2,1),(3,0)]:
        upsampled=merge(m.ups[j](pack(x,p)),p)
        x=block(torch.cat((upsampled,skip[i]),1),m.decoders[j],p,True)
    return m.head(x)
def full_kernel_check(m,x,r,p,u):
    # Independent reference, using the actual ConvTranspose2d weight axes.
    with torch.autocast('cuda',enabled=False):
        w=m.ups[1].weight.float()
        n=x.shape[-1]*2
        j=torch.arange(n,device=x.device)
        idx=(j//(2*r))*r+j%r
        key=(j//p)%2
        source=x.index_select(-2,idx).index_select(-1,idx).float()
        # Test both block interiors and edges at all four filter offsets.
        for a,b in itertools.product([0,1],repeat=2):
            ys=j[key==a];xs=j[key==b]
            yy=ys[torch.linspace(0,len(ys)-1,9,device=j.device).long()]
            xx=xs[torch.linspace(0,len(xs)-1,9,device=j.device).long()]
            patches=source.index_select(-2,yy).index_select(-1,xx).movedim(1,-1)
            ref=patches.double()@w[:,:,a,b].double()+m.ups[1].bias.double()
            val=u.index_select(-2,yy).index_select(-1,xx).movedim(1,-1)
            # The actual convolutions run in FP16. Kernel reference is in double.
            dif=(ref-val.double()).abs()
            assert float(dif.mean())<0.003 and float(dif.amax())<.045,(float(dif.mean()),float(dif.amax()))
def phase_variants(m,states,check):
    op=m.ups[1]
    assert op.kernel_size==op.stride==(2,2) and op.padding==op.output_padding==(0,0)
    assert op.dilation==(1,1) and op.groups==1
    for k,p in PITCH.items():
        for pool in (0,1):
            state=states[k,pool]
            d3=through_d3(m,state,p)
            tied_results=[]
            for h,q in STEP.items():
                z=merge(op(pack(d3,q)),q)
                hand=switch(z,q,5-q)
                mean=tied(z,q)
                if check:
                    assert torch.equal(z,switch(z,q,q))
                    plain=remaining(m,z,state,p)
                    assert torch.equal(plain,change(m,state,k,h))
                    assert torch.equal(mean,switch(mean,q,5-q))
                    if k=='S' and not pool:full_kernel_check(m,d3,q,5-q,hand)
                yield f'{k}r{pool}{q}{5-q}',back(remaining(m,hand,state,p),SIDE)
                yield f'{k}r{pool}{q}m',back(remaining(m,mean,state,p),SIDE)

def summarize():
    from summary19 import raw,wide,publish,dump,VALS
    full=pd.concat([raw('h2',tag) for tag in TAGS],ignore_index=True)
    out=[];photo=[]
    assert all(q.arm.nunique()==44 for _,q in full.groupby('tag'))
    for met in VALS+['D1_min5']:
        a=wide(full[full.n>=5] if met=='D1_min5' else full,'D1' if met=='D1_min5' else met)
        v={};pieces=[]
        for k in ['S','D']:
            cell=[]
            for b in [0,1]:
                q=k+'r'+str(b)
                x=a[k+str(b*3)];y=a[k+str(b*3+4)]
                rs=a[q+'23'];kt=a[q+'32']
                lo=a[q+'3m'];hi=a[q+'2m']
                r=.5*(rs-x+y-kt);u=.5*(kt-x+y-rs)
                w=dict(actual=y-x,route=r,phase=u,route_first=rs-x,phase_first=kt-x,
                       route_last=y-kt,phase_last=y-rs,interaction=y-rs-kt+x,
                       tied=hi-lo,removed=(y-x)-(hi-lo),route_minus_phase=r-u,
                       Y33=x,Y22=y,Y23=rs,Y32=kt,Y3m=lo,Y2m=hi)
                np.testing.assert_allclose(w['route']+w['phase'],w['actual'],atol=1e-9)
                v.update({k+str(b)+'_'+n:z for n,z in w.items()})
                cell.append(w)
            for name in cell[0]:v[k+'_'+name]=.5*(cell[0][name]+cell[1][name])
            v[k+'_total']=a[k+'7']-a[k+'0']
            v[k+'_pool']=v[k+'_total']-v[k+'_actual']
        for name in [*cell[0],'total','pool']:
            v['gap_'+name]=v['D_'+name]-v['S_'+name]
        np.testing.assert_allclose(v['gap_pool']+v['gap_route']+v['gap_phase'],v['gap_total'],atol=1e-9)
        publish(out,'phase',met,v,photo if met=='D1' else None)
    dump('phase',out,photo,['D1'],['gap_actual','gap_route','gap_phase','gap_tied','gap_removed'])
if __name__=='__main__':summarize()