"""Post-spatial 2x2 placebo controls with the identical edited cells and identical post-clamp L2 at each of them."""
import space20 as reference
from bench import *
from photo20 import pack20
CHOICE=['real','shift','perm','both']
def equal_cells(f,spatial,map_,audit,key):
    if map_ is None:
        for label in ['local']+CHOICE:yield label,None
        return
    ix=torch.as_tensor(map_[0],device=f.device)
    current=f.flatten(2)
    base=current.index_select(2,ix).float()
    def place(v):return current.index_copy(2,ix,v).view_as(f)
    vec=spatial.flatten(2).index_select(2,ix)
    off=spatial.roll((spatial.shape[-1]//2,)*2,(-2,-1)).flatten(2).index_select(2,ix)
    def perm(v):
        assert v.shape[1]==256
        return v.reshape(1,8,32,-1).roll(16,2).reshape_as(v)
    def clip(v):return v.clamp_min(0).to(f.dtype)
    alternative=clip(base+vec)
    yield 'local',place(alternative)
    full=clip(base+torch.stack([vec,off,perm(vec),perm(off)])).float()-base
    norm=torch.linalg.vector_norm(full,dim=2,keepdim=True)
    target=norm.amin(0,keepdim=True)
    v=clip(base+full*(target/norm.clamp_min(1.e-12)))
    measured=torch.linalg.vector_norm(v.float()-base,dim=2,keepdim=True)
    err=measured.amax(0)-measured.amin(0)
    n=target.sum()
    data=torch.stack([n,err.sum(),(err/target[0].clamp_min(1.e-12)).max(),(target>0).sum().float(),
                      norm[0].square().sum(),target.square().sum(),(v<0).sum().float()]).cpu().tolist()
    assert data[-1]==0 and data[1]/max(data[0],1.e-12)<.0005
    audit[key+'_cells']+=len(ix)
    for n,x in zip(['size','error','worst','positive','nominal','actual'],data):
        k=key+'_'+n
        if n=='worst':audit[k]=max(audit[k],x)
        else:audit[k]+=x
    for name,val in zip(CHOICE,v):yield name,place(val)
def build(tag,row,ls,audit):
    assert ls
    r=Ref(row)
    a=reference.anchors(r,ls)
    x=norm(rgb(row['uid']))
    for key in 'zh':
        for k in ['cells','size','error','worst','positive','nominal','actual']:audit[key+'_'+k]=0
    meta={}
    source=reference.generate20(tag,r,ls,a,x,meta)
    def generator(m,t,verify,groups):
        # Only the partition function is exchanged in this single-threaded evaluation process.
        # The reference file and original generator remain untouched on disk.
        first=reference.changes
        try:
            reference.changes=equal_cells
            yield from source(m,t,verify,groups)
        finally:reference.changes=first
        for key in 'zh':
            for k in ['cells','size','error','worst','positive','nominal','actual']:
                audit[key+'_'+k]=meta.get(key+'_'+k,0)
    for key in 'zh':
        for k in ['cells','size','error','worst','positive','nominal','actual']:meta[key+'_'+k]=0
    return SIDE,generator,True
def run(tag,smoke=False):
    key='content20'
    d=execute(tag,key,build,14,only_oriented=True,store_points=True,smoke=smoke)
    if not smoke:
        quality=getdata(key+'_quality',tag)
        for k in 'zh':
            assert quality[k+'_size'].min()>0 and quality[k+'_actual'].sum()>0
            print(k,'energy retained',quality[k+'_actual'].sum()/quality[k+'_nominal'].sum(),'L2 error',
                      quality[k+'_error'].sum()/quality[k+'_size'].sum(),'cells',quality[k+'_positive'].sum(),quality[k+'_cells'].sum())
        folder=ARCH/key/tag
        pack20(list(folder.glob('*.json'))+list(folder.glob('*.npz')),META,key+'_'+tag)
    print(stamp(),'GPU max',round(torch.cuda.max_memory_allocated()/1.e9,2),'GB')
if __name__=='__main__':
    if '--smoke' in sys.argv:run('I27',True)
    for tag in ALL if '--all' in sys.argv else [t for t in sys.argv if t in ALL]:run(tag)
    print(stamp(),'END content20')
