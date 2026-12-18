"""Use the same paired linear probe to rank against all ring pixels in an unseen photo.

The final classifier is fitted on other images only. The two views of one image
share one vector. No cutoff or feature is chosen from that image's scores.
"""
from common import *
from paired import SIDE,layout,batches,collect
from decode import split_id,load,ridge
import argparse

def weights_for(tag):
    acts,df,sizes=load(tag)
    weights=1./df.n.to_numpy()
    out={}
    for domain in ('IDRiD','MAPLES'):
        for group in range(-1,5):
            fit=df.domain.ne(domain) if group<0 else df.domain.eq(domain)&df.group.ne(group)
            test=df.domain.eq(domain) if group<0 else df.domain.eq(domain)&df.group.eq(group)
            assert not set(df.uid[fit])&set(df.uid[test])
            offset=0;coeff={}
            for k,n in sizes.items():
                v=acts[:,fit,offset:offset+n].reshape(-1,n)
                c=ridge(v,np.tile(weights[fit],2))
                coeff[k]=torch.as_tensor(c,dtype=torch.float32,device='cuda')
                offset+=n
            assert coeff['logit'].item()>0
            out[domain,group]=coeff
    return out

def measurements(r,a):
    n=len(r.pos)
    cr=np.where(r.ok,a[:5*n].reshape(n,5),-1e6)
    bg=a[5*n:]
    y=local_scores(r,cr,bg,True)
    def partial(u):
        ranking=np.sort(bg)
        above=(np.searchsorted(ranking,u,'left')+np.searchsorted(ranking,u,'right'))*.5
        return np.clip(1-(1-above/len(bg))/.03,0,1).mean()
    return {k:y[k] for k in ['D1','D0','D1_5','D1_30','auc']}|dict(
             pAUC3=partial(cr[:,0]),score=cr[:,0].mean(),tail=y['cut'])

def maps(a,b,w,grid):
    # Linear readout commutes with bilinear positional sampling. Reusing the
    # score maps also lets us deliberately match the coarser spatial lattice.
    for name,feat in a.items():
        n=feat.shape[-1]
        u=w[name]@feat[b].float().flatten(1)
        s=u.reshape(1,-1,n,n)
        def read(t):return F.grid_sample(t,grid,align_corners=False)[0,:,0]
        v=read(s)
        yield name,v
        if name in ('E0','P0','E1','P1','E2','P2','E3','P3','B','D3','D2','D1','D0','logit'):
            is_zoom=a['rgb'].shape[-1]!=SIDE
            # Both directions are controls for losing precision by resampling.
            sz=n*2//3 if is_zoom else n*3//2
            swap=F.interpolate(s,(sz,sz),mode='bilinear',align_corners=False)
            yield name+'_coarse',read(swap if is_zoom else F.interpolate(swap,(n,n),mode='bilinear',align_corners=False))

@torch.inference_mode()
def run(tag,smoke=False):
    weights=weights_for(tag);m=model(tag)
    roster=[r for r in cohort() if r['n']]
    if smoke:roster=roster[:3]
    dest=CACHE/'readout'/tag;dest.mkdir(parents=True,exist_ok=True)
    rows=[];start=time.monotonic()
    for i,row in enumerate(roster,1):
        uid,ds=row['uid'],row['domain']
        path=dest/(uid+'.json')
        if path.exists() and not smoke:
            rows.extend(json.loads(path.read_text()))
            continue
        r=Ref(row)
        x=norm(rgb(uid))
        wi=weights[ds,split_id(uid)];wc=weights[ds,-1]
        weights_img={k:torch.stack([wi[k],wc[k]]) for k in wi}
        groups,ids,local,nq,dist,neg=layout(r,False)
        vals={}
        for start_tile,t in batches(x,groups,2):
            for scale,view in [('native',t),('zoom',up(t,1.5))]:
                with torch.autocast('cuda',dtype=torch.float16):a=collect(m,view)
                for b in range(len(t)):
                    ind=np.flatnonzero(ids==b+start_tile)
                    q=torch.tensor(2*(local[ind,::-1].copy()+.5)/SIDE-1,device='cuda',dtype=torch.float32)[None,None]
                    outputs=dict(maps(a,b,weights_img,q))
                    block=torch.stack(list(outputs.values())).cpu().numpy()
                    if not ind.size:continue
                    if scale not in vals:
                        vals[scale]=np.full((len(block),2,nq),np.nan,np.float32)
                        names=list(outputs)
                    assert list(outputs)==names
                    vals[scale][:,:,ind]=block
                del a
        recs=[]
        for scale,z in vals.items():
            assert np.isfinite(z).all()
            for layer,pr in zip(names,z):
                for mode,p in zip(['within','cross'],pr):
                    res=measurements(r,p)
                    recs.append(dict(tag=tag,uid=uid,domain=ds,mode=mode,arm=scale,
                                     layer=layer.removesuffix('_coarse'),grid='coarse' if layer.endswith('_coarse') else 'direct',
                                     n=row['n'],**{k:float(v) for k,v in res.items()}))
        if not smoke:
            tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(recs));tmp.replace(path)
        rows.extend(recs)
        if i%10==0 or i in (1,len(roster)):status(start,i,len(roster),'readout',tag)
    if not smoke:table(DATA/f'readout_{tag}.csv',rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    for t in a.tags:run(t,a.smoke)
