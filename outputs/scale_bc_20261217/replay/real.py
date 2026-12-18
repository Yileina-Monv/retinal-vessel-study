"""Interventions centred on real reference points with counterbalanced orientation."""
from common import *
from paired import collect
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import argparse,math
S=192
R=S//2
def select(r,kind='near',limit=12):
    # The first centre is randomized by image. Subsequent ones cover the available sites.
    region=r.ring if kind in ('near','mid') else r.far
    ref=r.near if kind=='near' else (r.mid&region if kind=='mid' else r.fine)
    pts=np.argwhere(ref)
    if len(pts)==0:return []
    rng=np.random.default_rng(workseed(r.row['uid'],'ori_'+kind))
    pts=pts[rng.permutation(len(pts))]
    sk=skeletonize(r.v)
    yy,xx=np.mgrid[-6:7,-6:7];disk=xx*xx+yy*yy<=36
    dist=cv2.distanceTransform((~r.v).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    bg=region&~r.v&(dist>=2)
    out=[]
    pool=pts.copy()
    farthest=np.full(len(pool),1e6)
    while len(out)<limit and farthest.max()>=16:
        i=farthest.argmax()
        y,x=pool[i];farthest[i]=-1
        patch=sk[y-6:y+7,x-6:x+7]&disk
        if patch.sum()<5:continue
        xyz=np.c_[xx[patch],yy[patch]]
        val,vec=np.linalg.eigh(np.cov(xyz.T))
        strength=(val[1]-val[0])/(val.sum()+1e-9)
        if strength<.65:continue
        tangent=vec[:,1]
        normal=np.array([-tangent[1],tangent[0]])
        # Use nearest background along a perpendicular if possible. Both centres get the same warp.
        use=bg[y-6:y+7,x-6:x+7]&disk&(xx**2+yy**2>=9)
        if not use.any():continue
        loss=(abs(xx*tangent[0]+yy*tangent[1])+.5*abs(np.hypot(xx,yy)-4))
        j,k=np.unravel_index(np.where(use,loss,1000).argmin(),loss.shape)
        ny,nx=y+j-6,x+k-6
        tangent=r.aff[:,:2]@tangent
        tangent=tangent/np.linalg.norm(tangent)
        center,neg=r.coords(np.array([[y,x],[ny,nx]]))
        out.append(dict(y=int(y),x=int(x),ny=int(ny),nx=int(nx),
                        cx=float(center[0]),cy=float(center[1]),bx=float(neg[0]),by=float(neg[1]),
                        tx=float(tangent[0]),ty=float(tangent[1]),elong=float(strength)))
        farthest=np.minimum(farthest,((pool-[y,x])**2).sum(1))
    return out

def select_all():
    for kind in ['near','mid','far']:
        result=[]
        for row in cohort():
            if not row['n']:continue
            r=Ref(row)
            for j,a in enumerate(select(r,kind,12 if kind=='near' else 5)):
                result.append(dict(uid=row['uid'],domain=row['domain'],site=j,kind=kind,**a))
        table(DATA/f'sites_{kind}.csv',result)
        for d in ('IDRiD','MAPLES'):
            t=[i for i in result if i['domain']==d]
            print(kind,d,len(t),'points',len({i['uid'] for i in t}),'images',flush=True)

def sites(kind):
    rows=list(csv.DictReader((DATA/f'sites_{kind}.csv').open(encoding='utf-8-sig')))
    dic={}
    for r in rows:
        dic.setdefault(r['uid'],[]).append({k:(v if k in ('domain','uid','kind') else float(v) if k not in ('x','y','ny','nx','site') else int(v)) for k,v in r.items()})
    return dic

def patches(x,loc,negative=False):
    # The unchanged condition is an exact integer crop. Readouts use the subpixel GT location.
    offsets=np.array([[r['bx'],r['by']] if negative else [r['cx'],r['cy']] for r in loc])
    origins=np.round(offsets).astype(int)
    padded=F.pad(x,(R,R,R,R))
    t=torch.stack([padded[:,y:y+S,x0:x0+S] for x0,y in origins])
    c=torch.tensor(R+offsets-origins,dtype=torch.float32,device=x.device)
    tv=torch.tensor([[r['tx'],r['ty']] for r in loc],dtype=torch.float32,device=x.device)
    return t,c,tv
def deform(x,c,t,width=1,length=1,radius=36,mode='bilinear',full=False,phase=(0,0)):
    h=x.shape[-1]
    ij=torch.arange(h,device=x.device,dtype=torch.float32)
    coords=torch.stack(torch.meshgrid(ij,ij,indexing='xy'),-1)
    d=coords[None]-c[:,None,None,:]
    para=(d*t[:,None,None,:]).sum(-1,keepdim=True)*t[:,None,None,:]
    perp=d-para
    if full:w=1.
    else:
        a=((torch.linalg.vector_norm(d,dim=-1,keepdim=True)-9)/(radius-9)).clamp(0,1)
        w=1-a*a*(3-2*a)
    q=coords[None]+w*((1./width-1)*perp+(1./length-1)*para)
    q=q+q.new_tensor(phase)
    y=F.grid_sample(x,2*(q+.5)/h-1,mode=mode,padding_mode='border',align_corners=False)
    if not full:
        # Hold the surround exactly fixed to avoid floating-point changes at distant locations.
        y=torch.where((w>0).permute(0,3,1,2),y,x)
    return y

def read_center(z,c):
    return F.grid_sample(z.float(),(2*(c+.5)/z.shape[-1]-1)[:,None,None,:],align_corners=False).flatten()
def readouts(z,c):
    p=z.float().sigmoid()
    return torch.stack([read_center(z,c),read_center(p,c)],1)
def pathways(m,a,b,c,other=None):
    # State order E0, E1, E2, E3, B is encoded by bits 0..4, zero denotes unmodified.
    def read(z):
        repeats=len(z)//len(c)
        origin=read_center(z,c.repeat(repeats,1))
        if other is None:return origin
        return torch.stack([origin,read_center(z,other.repeat(repeats,1))],1)
    # Compute shared prefixes once, preserve natural decoder interactions.
    items=[a['B'],b['B']]
    for j,i in enumerate((3,2,1,0)):
        inputs=[]
        for y in items:
            u=m.ups[j](y)
            for v in (a,b):
                inputs.append(torch.cat((u,v[f'E{i}']),1))
        items=[]
        # Moderate batch size keeps the full-resolution decoder under the GPU budget.
        batch=max(1,12//len(c))
        for k in range(0,len(inputs),batch):
            h=m.decoders[j](torch.cat(inputs[k:k+batch]))
            if i==0:
                h=read(m.head(h))[:,None]
            items.extend(h.split(len(c)))
    v=torch.cat(items,1)
    ref=torch.stack([read(a['logit']),read(b['logit'])],1)
    err=(v[:,[0,-1]]-ref).abs().max()
    assert float(err)<.07,float(err)
    return v
def shap_matrix():
    mat=np.zeros((32,5))
    for i in range(5):
        for mask in range(32):
            if mask&(1<<i):continue
            n=mask.bit_count()
            w=1/(5*math.comb(4,n))
            mat[mask+(1<<i),i]+=w;mat[mask,i]-=w
    return mat
def conditions(x,c,t,extended):
    yield 'base',x
    yield 'width',deform(x,c,t,1.5,1)
    yield 'length',deform(x,c,t,1,1.5)
    yield 'both',deform(x,c,t,1.5,1.5)
    yield 'widefield',deform(x,c,t,1.5,1.5,full=True)
    if extended:
        for k,w,l in [('thin',2/3,1),('short',1,2/3),('narrow',2/3,2/3),
                      ('width125',1.25,1),('width2',2.,1),('length2',1,2.)]:
            yield k,deform(x,c,t,w,l)
        for k,w,l in [('width',1.5,1),('length',1,1.5),('both',1.5,1.5)]:
            yield k+'_cubic',deform(x,c,t,w,l,mode='bicubic')
        # Center-preserving all-image enlargement does not use a different source of information.
        yield 'widefield_x',deform(x,c,t,1.5,1.,full=True)
        yield 'widefield_y',deform(x,c,t,1.,1.5,full=True)
        yield 'sham',deform(x,c,t,1.,1.)
@torch.inference_mode()
def run(tag,kind,do_paths=False,smoke=False):
    m=model(tag);start=time.monotonic()
    jobs=list(sites(kind).items())
    if smoke:jobs=jobs[:3]
    outputs=[];components=[]
    for j,(uid,points) in enumerate(jobs,1):
        x=norm(rgb(uid))
        for idx in range(0,len(points),6):
            ls=points[idx:idx+6]
            res=[dict(tag=tag,kind=kind,uid=uid,domain=r['domain'],site=r['site']) for r in ls]
            for negative,prefix in [(False,'t'),(True,'b')]:
                t,c,v=patches(x,ls,negative)
                with torch.autocast('cuda',dtype=torch.float16):
                    scores={}
                    states={}
                    for key,inputs in conditions(t,c,v,kind=='near' and tag in ('I27','M27')):
                        if do_paths and key in ('base','width','both'):
                            a=collect(m,inputs)
                            states[key]=a
                            y=a['logit']
                        else:y=m(inputs)
                        scores[key]=readouts(y,c)
                    if do_paths:
                        for key in ('width','both'):
                            vals=pathways(m,states['base'],states[key],c).cpu().numpy()
                            phi=vals@shap_matrix()
                            assert np.max(abs(phi.sum(1)-(vals[:,31]-vals[:,0])))<1e-5
                            for p,u,hh in zip(res,vals,phi):
                                components.append(dict(**{k:p[k] for k in ['tag','kind','uid','domain','site']},
                                     site_type=prefix,warp=key,**dict(zip(('E0','E1','E2','E3','B'),hh)),
                                     **{f'z{i}':v for i,v in enumerate(u)}))
                arr=torch.stack(list(scores.values()),1).cpu().numpy()
                for p,vals in zip(res,arr):
                    for key,(zz,pp) in zip(scores,vals):
                        p[prefix+'_'+key]=zz
                        p[prefix+'p_'+key]=pp
            outputs.extend(res)
        if j in (1,len(jobs)) or j%20==0:status(start,j,len(jobs),'real',kind,tag)
    if not smoke:
        table(DATA/f'real_{kind}_{tag}.csv',outputs)
        if do_paths:table(DATA/f'paths_{kind}_{tag}.csv',components)
    else:
        print('checks',len(outputs),len(components),max(abs(r['t_sham']-r['t_base']) for r in outputs if 't_sham' in r))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--select',action='store_true')
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--kinds',nargs='+',default=['near','mid','far'])
    ap.add_argument('--paths',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.select:select_all()
    else:
        for k in args.kinds:
            for t in args.tags:run(t,k,args.paths and k=='near',args.smoke)
