"""Simultaneous, bounded edits to real sites. Re-score *all* background at each dose.

All altered RGB inputs are made at the native scale. Overlapping sites are
combined by a weighted local mean. Restored color signals have exactly the
same scalar spatial map in either RGB units or network standardized units.
"""
from common import *
from paired import SIDE,CORE,HALO,read,evaluate
from real import patches,sites,S
from contrast import residual
import argparse

def edits(x,ls,px):
    t,c,v=patches(x,ls)
    b=c+t.new_tensor([[a['bx']-a['cx'],a['by']-a['cy']] for a in ls])
    rot=torch.stack([-v[:,1],v[:,0]],1)
    origins=np.rint([[a['cx'],a['cy']] for a in ls]).astype(int)
    for center,tangent in [(c,v),(b,v),(c,rot)]:
        sig,w=residual(t,center,tangent,px,include_weight=True)
        h,width=x.shape[-2:]
        full=x.new_zeros((4,h+S,width+S))
        values=torch.cat([sig,w],1)
        for (ix,iy),z in zip(origins,values):
            full[:,iy:iy+S,ix:ix+S]+=z
        # Full weights give the mean in overlapped cores, feathering is left unchanged.
        view=full[:,S//2:S//2+h,S//2:S//2+width]
        yield view[:3]/view[3:].clamp_min(1)

def limiting(fill,d,lower,upper,unit):
    # A common scalar residual is restricted to the intersection of feasible
    # intensities in the three channels. There is no arm-dependent clipping.
    lo=((lower-fill)*unit).amax(1,keepdim=True)
    hi=((upper-fill)*unit).amin(1,keepdim=True)
    assert (lo<=hi+1e-5).all()
    return torch.clamp(d[:,1:2]*unit[:,1:2],min=lo,max=hi)

def inputs(t,changes):
    d,off,rot=changes
    mean=t.new_tensor(NORM['mean'])[None,:,None,None]
    std=t.new_tensor(NORM['std'])[None,:,None,None]
    low=-mean/std;high=(1-mean)/std
    fill=t-d
    g=t.new_tensor([0.,1.,0.])[None,:,None,None]
    yield 'original',t
    yield 'erase',fill
    yield 'half',t-.5*d
    yield 'boost',torch.clamp(t+.5*d,min=low,max=high)
    yield 'erase_g',t-g*d
    yield 'erase_rb',fill+g*d
    yield 'rotated',t-rot
    yield 'offsite',t-off
    for unit,key in [(torch.ones_like(std),'std'),(std,'rgb')]:
        delta=limiting(fill,d,low,high,unit)
        for j,c in enumerate('rgb'):
            signal=torch.zeros_like(t)
            signal[:,j:j+1]=delta/unit[:,j:j+1]
            yield key+'_'+c,fill+signal

FOCUS=[0,2,8,10,21,23,29,31]
def patch_all(m,erased,original,active,verify,focus=False):
    """Branch in decoder order B, E3, E2, E1, E0. Keep one batch-one arithmetic path."""
    # An unaffected window is identical in all states, irrespective of the GN layers.
    if not active:
        result=read(m(original))
        for j in (FOCUS if focus else range(32)):yield j,result
        return
    def encode(image):
        a=[]
        for i,b in enumerate(m.encoders):
            image=b(image)
            a.append(image)
            if i<4:image=F.max_pool2d(image,2)
        return a
    sources=encode(erased),encode(original)
    def descend(z,code,i):
        if i<0:
            logit=m.head(z)
            if verify and code in [0,31]:
                assert torch.equal(logit,m(original if code else erased))
            yield code,read(logit)
            return
        u=m.ups[3-i](z)
        for flag in range(2):
            if focus and not any((target>>i)==((code+(flag<<i))>>i) for target in FOCUS):continue
            val=m.decoders[3-i](torch.cat((u,sources[flag][i]),1))
            yield from descend(val,code+(flag<<i),i-1)
    try:
        for flag in range(2):yield from descend(sources[flag][4],flag<<4,3)
    finally:
        # Recursive local generators can retain both large encoder states until cyclic GC.
        # Break their reference cycle as soon as this window has been scored.
        del descend

def generator(x,ls,px,audit,paths=False,focus=False):
    variants=edits(x,ls,px)
    shifts=(next(variants),) if paths else tuple(variants)
    d=shifts[0].unsqueeze(0)
    mean=x.new_tensor(NORM['mean'])[None,:,None,None]
    std=x.new_tensor(NORM['std'])[None,:,None,None]
    fill=x.unsqueeze(0)-d
    for unit,key in [(torch.ones_like(std),'std'),(std,'rgb')]:
        q=limiting(fill,d,-mean/std,(1-mean)/std,unit)
        raw=d[:,1:2]*unit[:,1:2]
        audit['retained_'+key]=float(q.square().sum()/raw.square().sum())
    energy=d.square().sum((0,2,3))
    audit['green_energy_share']=float(energy[1]/energy.sum())
    audit['pixels']=int((d.abs().amax(1)>1e-6).sum())
    def fun(m,t,verify,groups):
        def tile(z,iy,ix):
            y=iy*CORE-HALO;u=ix*CORE-HALO
            h,w=z.shape[-2:]
            out=t.new_zeros((3,SIDE,SIDE))
            y0,y1=max(y,0),min(y+SIDE,h)
            x0,x1=max(u,0),min(u+SIDE,w)
            out[:,y0-y:y1-y,x0-u:x1-u]=z[:,y0:y1,x0:x1]
            return out
        changes=[torch.stack([tile(d,iy,ix) for iy,ix in groups]) for d in shifts]
        if paths:
            delta=changes[0]*t.new_tensor([0.,1.,0.])[None,:,None,None]
            active=bool(torch.any(delta!=0))
            for key,s in [('n',1.),('z',1.5)]:
                for code,p in patch_all(m,up(t-delta,s),up(t,s),active,verify,focus):
                    yield key+'_'+str(code),p
            return
        for key,image in inputs(t,changes):
            if verify:
                test=image*std+mean
                assert test.min()>=-.0001 and test.max()<=1.0001 and torch.isfinite(test).all(),key
            for scale,v in [('n',image),('z',up(image,1.5))]:
                yield scale+'_'+key,read(m(v))
    return fun

@torch.inference_mode()
def run(tag,smoke=False,paths=False,focus=False,deadline=None):
    paths=paths or focus
    m=model(tag);rows=[];checks=[]
    stem='signal_focus' if focus else 'signal_paths' if paths else 'signal_test'
    folder=CACHE/stem/tag;folder.mkdir(exist_ok=True,parents=True)
    meta={r['uid']:r for r in cohort()};start=time.monotonic()
    jobs=list(sites('near').items())
    if smoke:jobs=jobs[:3]
    for i,(uid,ls) in enumerate(jobs,1):
        if deadline is not None and time.monotonic()>deadline:
            print('Time limit, cached completed images. Continue with the same arguments.',flush=True)
            return False
        row=meta[uid];dest=folder/(uid+'.json')
        if dest.exists() and not smoke:
            block=json.loads(dest.read_text())
            rows+=block['rows'];checks.append(block['audit'])
            continue
        ref=Ref(row)
        points={tuple(p):i for i,p in enumerate(ref.pos)}
        pick=np.array([points[a['y'],a['x']] for a in ls])
        assert len(np.unique(pick))==len(pick)
        other=np.setdiff1d(np.arange(row['n']),pick)
        audit=dict(tag=tag,domain=row['domain'],uid=uid,sites=len(ls))
        fun=generator(norm(rgb(uid)),ls,row['scale_px'],audit,paths,focus)
        out,stuff=evaluate(m,tag,row,stem,True,(SIDE,fun,True))
        orig={a['arm'].split('_')[0]:a['cut'] for a in out if a['arm'].endswith('_31' if paths else '_original')}
        if paths:
            assert len(orig)==2 and len(out)==(16 if focus else 64)
            if not smoke:np.savez(folder/(uid+'.npz'),pick=pick,cut=[a['cut'] for a in out],**stuff)
        for rec,targets in zip(out,stuff['targets']):
            s,key=rec['arm'].split('_',1)
            cut=rec['cut'];u,v=targets
            rec.update(scale=s,edit=key,sites=len(ls),site_D0=rate(u[pick]>cut),site_D1=rate(v[pick]>cut),
                      site_p=rate(u[pick]),site_peak=rate(v[pick]),unchanged_cut_D1=rate(v[pick]>orig[s]),
                      other_D1=rate(v[other]>cut),rest=len(other))
            if paths:
                rec['peak_margin']=rate(logit(v[pick])-logit(cut))
                rec['center_margin']=rate(logit(u[pick])-logit(cut))
            assert np.isfinite([rec['site_D0'],rec['site_D1'],rec['D1']]).all()
        for a in out:
            for k in a:
                if isinstance(a[k],np.generic):a[k]=a[k].item()
        if not smoke:
            tmp=dest.with_suffix('.pending')
            tmp.write_text(json.dumps(dict(rows=out,audit=audit)));tmp.replace(dest)
        rows+=out;checks.append(audit)
        if i%10==0 or i in (1,len(jobs)):status(start,i,len(jobs),stem,tag)
    if not smoke:
        table(DATA/f'{stem}_{tag}.csv',rows)
        if not paths:table(DATA/f'signal_check_{tag}.csv',checks)
    else:print(checks)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--paths',action='store_true')
    ap.add_argument('--focus',action='store_true',help='Factorial of E1, E3 and all remaining paths')
    ap.add_argument('--minutes',type=float)
    a=ap.parse_args()
    deadline=time.monotonic()+a.minutes*60 if a.minutes else None
    for t in a.tags:
        if run(t,a.smoke,a.paths,a.focus,deadline) is False:break
