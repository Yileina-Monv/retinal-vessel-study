"""Angular rank maps for the same preselected real cases as examples.py."""
from read_ring import weights_for,maps
from paired import layout,batches,collect,HALO,SIDE,CORE
from common import *
from stats import rd
import pandas as pd
NAMES=['E1','P2','E3','B','D3','D2','logit']
R=21

@torch.inference_mode()
def project(m,ws,r,xy,ref):
    uid=r.row['uid']
    x=norm(rgb(uid))
    pos,neg=r.cross.reshape(-1,2),r.bg
    patch=np.stack(np.mgrid[-R:R+1,-R:R+1],axis=-1)[...,::-1]+np.array(xy)
    raw=r.coords(np.vstack([pos,neg,patch.reshape(-1,2)[:,::-1]]))[:,::-1]
    tiles=np.floor(raw/CORE).astype(int)
    groups,idx=np.unique(tiles,axis=0,return_inverse=True)
    local=raw-tiles*CORE+HALO
    nex=len(pos);nbg=len(neg);end=nex+nbg
    results=np.full((2,len(NAMES),len(raw)),np.nan,dtype='f')
    # Compute two identical output columns to preserve the same 2xC readout shape.
    w={k:torch.stack([v,v]) for k,v in ws.items() if k in NAMES}
    for start,t in batches(x,groups,2):
        for j,u in enumerate([t,up(t,1.5)]):
            with torch.autocast('cuda',dtype=torch.float16):
                a={k:v for k,v in collect(m,u).items() if k in NAMES or k=='rgb'}
            for b in range(len(t)):
                sel=np.flatnonzero(idx==b+start)
                v=torch.as_tensor(2*(local[sel,::-1].copy()+.5)/SIDE-1,device='cuda',dtype=torch.float32)
                for h,name in enumerate(NAMES):
                    f=a[name][b].float()
                    score=(w[name]@f.flatten(1)).reshape(1,2,*f.shape[-2:])
                    pr=F.grid_sample(score,v[None,None],align_corners=False)[0,1,0]
                    results[j,h,sel]=pr.cpu().numpy()
            del a
    assert np.isfinite(results).all()
    ranks=[];audit=[]
    for j,arm in enumerate(['native','zoom']):
        values=[]
        for layer,p in zip(NAMES,results[j]):
            cr=np.where(r.ok,p[:nex].reshape(-1,5),-1e6)
            bg=np.sort(p[nex:end])
            rank=lambda v:(len(bg)-np.searchsorted(bg,v,'left'))*1000/r.row['ring']
            grid=rank(p[end:]).reshape(2*R+1,-1)
            q=15*r.row['ring']//1000
            center_rank=min([grid[R+dy,R+dx] for dy,dx in CROSS])
            d1=(cr.max(1)>bg[-q-1]).mean()
            posrow=np.flatnonzero(np.all(r.pos==xy[::-1],axis=1)).item()
            assert abs(float(rank(cr[posrow].max()))-center_rank)<.0001
            prev=ref[(ref.arm==arm)&(ref.layer==layer)].iloc[0]
            audit.append(dict(uid=uid,domain=r.row['domain'],arm=arm,layer=layer,
                rank_pm=center_rank,hit=int(center_rank<=15),D1=d1,previous=prev.D1,cut_change=bg[-q-1]-prev['tail']))
            values.append(grid)
        ranks.append(values)
    return np.array(ranks),audit

def draw(cases,ranks):
    from figures import plt,keep,TEAL,RUST
    from matplotlib.patches import Circle
    from matplotlib.colors import LinearSegmentedColormap,PowerNorm
    cmap=LinearSegmentedColormap.from_list('rankmap',['#fff1a5','#45b7a2','#205875','#0e2038'])
    for direction,name in [(1,'rescued'),(-1,'lost')]:
        fig,axes=plt.subplots(4,len(NAMES),figsize=(14,8.8))
        fig.subplots_adjust(wspace=.095,hspace=.38)
        for j,row in enumerate([p for p in cases if p.direction==direction]):
            for s,scale in enumerate(['1×','1.5×']):
                for i,(stage,vals) in enumerate(zip(NAMES,ranks[row.uid][s])):
                    ax=axes[j*2+s,i];ax.set_xticks([]);ax.set_yticks([])
                    ax.imshow(vals,cmap=cmap,norm=PowerNorm(.55,vmin=0,vmax=100),interpolation='nearest')
                    if vals.min()<15<vals.max():ax.contour(vals,levels=[15],colors='white',linewidths=.65)
                    ax.add_patch(Circle((R,R),3.5,fill=False,edgecolor='#ff6847',lw=1.3))
                    rank=min(vals[R+dy,R+dx] for dy,dx in CROSS)
                    ax.set_xlabel(f'{rank:.1f}‰',labelpad=4,color=TEAL if rank<=15 else RUST,fontsize=10,weight='bold')
                    if not i:ax.set_ylabel(row.domain+'  '+scale,fontsize=11,weight='bold')
                    if j+s==0:ax.set_title('输出' if stage=='logit' else stage,loc='center')
        keep(fig,'layers_'+name)

def main():
    cache=CACHE/'projection.npz'
    cases=list(rd('examples').itertuples())
    if not cache.exists():
        meta={p['uid']:p for p in cohort()}
        coeff=weights_for('I27');m=model('I27')
        ref=rd('readout_I27').query('grid=="direct" and mode=="cross"')
        out=[];ranks={}
        for p in cases:
            r=Ref(meta[p.uid])
            a,b=project(m,coeff[p.domain,-1],r,[p.x,p.y],ref[ref.uid==p.uid])
            out.extend(b)
            ranks[p.uid]=a
            print(p.uid,abs(np.array([z['D1']-z['previous'] for z in b])).max(),flush=True)
        table(DATA/'projection.csv',out)
        np.savez(cache,**ranks)
    with np.load(cache) as ranks:draw(cases,ranks)
if __name__=='__main__':main()
