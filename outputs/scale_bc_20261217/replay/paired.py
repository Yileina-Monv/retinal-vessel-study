"""Coextensive native and enlarged windows, per-layer samples and directed grid crossings.

For cuts a,b enclosing just one operation, the only change is doing that operation
on the source grid before transfer vs doing it after transfer on the destination.
All earlier skips share the same transfer. No training and no mixing across photos.
"""
from common import *
from scipy.spatial import cKDTree
import argparse
SIDE=416
CORE=256
HALO=(SIDE-CORE)//2
BIG=SIDE*3//2
assert SIDE%32==0
BLOCKS=['E0','P0','E1','P1','E2','P2','E3','P3','B','U3','D3','U2','D2','U1','D1','U0','D0','logit']
CUTS=['rgb']+BLOCKS[:-1]
DIRS=['zn','nz']
def collect(m,x):
    a={'rgb':x}
    for i,block in enumerate(m.encoders):
        if not i:
            x=block[0](x)
            a['E0_conv']=x
            x=block[2](block[1](x))
            a['E0_relu']=x
            for op in list(block.children())[3:]:x=op(x)
        else:x=block(x)
        a[f'E{i}' if i<4 else 'B']=x
        if i<4:
            x=F.max_pool2d(x,2)
            a[f'P{i}']=x
    for j,i in enumerate((3,2,1,0)):
        x=m.ups[j](x)
        a[f'U{i}']=x
        x=m.decoders[j](torch.cat((x,a[f'E{i}']),1))
        a[f'D{i}']=x
    a['logit']=m.head(x)
    return a

def tail(m,a,cut):
    x=a[cut]
    for k in BLOCKS[BLOCKS.index(cut)+1 if cut!='rgb' else 0:]:
        if k=='logit':return m.head(x)
        if k=='B':x=m.encoders[4](x)
        elif k[0]=='E':x=m.encoders[int(k[1])](x)
        elif k[0]=='P':x=F.max_pool2d(x,2)
        elif k[0]=='U':x=m.ups[3-int(k[1])](x)
        else:
            i=int(k[1])
            x=m.decoders[3-i](torch.cat((x,a[f'E{i}']),1))
    return x

def interp(x,sz,kind='linear'):
    size=(sz,sz)
    if kind=='area' and x.shape[-1]>sz:return F.interpolate(x,size=size,mode='area')
    return F.interpolate(x,size=size,mode='bilinear',align_corners=False)
def read(z,side=SIDE):
    p=z.float().sigmoid()
    if p.shape[-1]!=side:p=F.interpolate(p,size=(side,side),mode='area')
    return p[:,0]

def switches(m,n,z,kind='linear',cuts=CUTS,shams=()):
    for direct,src,dest in [('zn',z,n),('nz',n,z)]:
        need=set(cuts)|set(shams)|{'E0','E1','E2','E3','U0'}
        s={k:interp(src[k],dest[k].shape[-1],kind) for k in need}
        for key in cuts:
            yield direct+'_'+key,read(tail(m,s,key))
        if shams:
            back={k:interp(s[k],src[k].shape[-1],kind) for k in need}
            for key in shams:
                yield direct+'_sham_'+key,read(tail(m,back,key))
        # Two single-path swaps at the last concatenation, in both directions.
        for key in ['E0','U0']:
            yy={'U0':dest['U0'],'E0':dest['E0'],key:s[key]}
            yield direct+'_only_'+key,read(tail(m,yy,'U0'))

def phase_controls(m,n,z):
    for t,data in [('n',n),('z',z)]:
        x=data['rgb']
        votes=[read(data['logit'])]
        for dy,dx in [(1,0),(0,1),(1,1)]:
            y=m(torch.roll(x,(dy,dx),(-2,-1)))
            p=read(torch.roll(y,(-dy,-dx),(-2,-1)))
            yield t+f'_p{dy}{dx}',p
            votes.append(p)
        yield t+'_mean4',torch.stack(votes).mean(0)

def same_norm(m,src,donor):
    # donor moments obtained from the same window before any intervention.
    # Replay on src geometry, entirely with that window's own convolutional features.
    def block(layers,x,orig):
        for i in [0,3]:
            v=layers[i](x)
            g=layers[i+1]
            ref=layers[i](orig)
            vv=ref.float().reshape(len(x),g.num_groups,-1)
            var,mu=torch.var_mean(vv,dim=-1,correction=0,keepdim=True)
            y=(v.float().reshape(len(x),g.num_groups,-1)-mu)*torch.rsqrt(var+g.eps)
            x=F.relu(y.reshape_as(v)*g.weight[None,:,None,None]+g.bias[None,:,None,None]).to(v.dtype)
            orig=layers[i+2](g(ref))
        return x
    s=[]
    x=src['rgb']
    for i,b in enumerate(m.encoders):
        x=block(b,x,donor[f'P{i-1}'] if i else donor['rgb'])
        if i<4:s.append(x);x=F.max_pool2d(x,2)
    for j,i in enumerate((3,2,1,0)):
        x=block(m.decoders[j],torch.cat((m.ups[j](x),s[i]),1),
                torch.cat((donor[f'U{i}'],donor[f'E{i}']),1))
    return m.head(x)

def get_background(r):
    # Prefer a negative a few reference pixels away from the vessel and within the same ring.
    # No model score enters this pairing. A deterministic nearest-shell fallback is recorded.
    dist=cv2.distanceTransform((~r.v).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    cand=r.bg[dist[tuple(r.bg.T)]>=2]
    assert len(r.bg)
    if not len(cand):cand=r.bg
    d,idx=cKDTree(cand).query(r.pos,k=min(24,len(cand)))
    if idx.ndim==1:d,idx=d[:,None],idx[:,None]
    best=idx[np.arange(len(d)),np.argmin(abs(d-4),axis=1)]
    neg=cand[best]
    return neg,np.linalg.norm(neg-r.pos,axis=1)

def layout(r,want_features,halo=HALO):
    yx=np.vstack([r.cross.reshape(-1,2),r.bg])
    neg,dist=get_background(r)
    # First N positives and N negatives use exactly the same cut and interpolation convention.
    probe=np.vstack([r.pos,neg]) if want_features else np.zeros((0,2),int)
    raw=r.coords(np.vstack([yx,probe]))[:,::-1]
    tiles=np.floor(raw/CORE).astype(int)
    groups,tid=np.unique(tiles,axis=0,return_inverse=True)
    tib=tid.reshape(-1)
    return groups,tib,raw-tiles*CORE+halo,len(yx),dist,neg

def batches(x,groups,limit=2,side=SIDE):
    # Keep a fixed grid over the entire image. Labels only select which computed tiles to read.
    h=(side-CORE)//2
    pad=F.pad(x,(h,h+CORE,h,h+CORE))
    for j in range(0,len(groups),limit):
        yield j,torch.stack([pad[:,y:y+side,x0:x0+side] for y,x0 in groups[j:j+limit]*CORE])

def read_features(a,q,b):
    # align_corners=False: registered pixel centre (x+.5)/side at every resolution.
    xy=2*(torch.as_tensor(q[:,::-1].copy(),device='cuda',dtype=torch.float32)+.5)/SIDE-1
    out={}
    for k,t in a.items():
        v=F.grid_sample(t[b:b+1].float(),xy[None,None],align_corners=False)[0,:,0].T
        out[k]=v
    return torch.cat(list(out.values()),1),{k:v.shape[1] for k,v in out.items()}

def samples(preds,tid,qs,offset):
    # Use the same nearest 1/32 pixel bilinear interpolation table as OpenCV remap.
    # Stack in small groups to avoid storing dense predictions of all interventions.
    labels=[];vals=[]
    def pack(mats):
        xx=torch.stack(mats).transpose(0,1).contiguous()
        return torch.cat([F.grid_sample(xx[i:i+1],q[None,None],align_corners=False)[0,:,0]
                          for i,q in enumerate(qs)],1)
    mats=[]
    for k,v in preds:
        labels.append(k)
        mats.append(v)
        if len(mats)==8:
            vals.append(pack(mats))
            mats=[]
    if mats:vals.append(pack(mats))
    return labels,torch.cat(vals).cpu().numpy()

def predict_blocks(m,x,n,z,mode):
    yield 'native',read(n['logit'])
    yield 'zoom',read(z['logit'])
    if mode=='layers':
        yield from phase_controls(m,n,z)
        yield 'z_native_stats',read(same_norm(m,z,n))
        yield 'n_zoom_stats',read(same_norm(m,n,z))
        return
    if mode=='cuts':
        yield from switches(m,n,z,shams=['E0','P0','E1','P1','E2','P2','B','D2','D1','U0','D0'])
    if mode=='area':
        yield from switches(m,n,z,kind='area',cuts=['rgb','E0','P0','E1','P1','E2','P2','B','D2','D1','U0','D0'])
    if mode=='confirm':
        yield from switches(m,n,z,cuts=['rgb','E0','P0','E1','P1','E2','P2','B','D2','D1','U0','D0'])

@torch.inference_mode()
def evaluate(m,tag,row,mode,verify=False,custom=None):
    uid=row['uid']
    r=Ref(row);npts=len(r.pos)
    x=norm(rgb(uid))
    get=mode=='layers'
    side=SIDE if custom is None else custom[0]
    assert side>=CORE and (side-CORE)%2==0
    groups,ids,local,nq,dist,neg=layout(r,get,(side-CORE)//2)
    allp=None
    feats={}
    for start,t in batches(x,groups,2 if get else 1,side):
        ix=[np.flatnonzero(ids[:nq]==j+start) for j in range(len(t))]
        inds=np.concatenate(ix)
        qs=[torch.tensor(2*(np.round(local[i,::-1]*32)/32+.5)/side-1,device='cuda',dtype=torch.float32) for i in ix]
        with torch.autocast('cuda',dtype=torch.float16):
            if custom is None:
                n=collect(m,t)
                z=collect(m,up(t,1.5))
            if custom is None and verify and start==0:
                for a in (n,z):
                    assert torch.equal(a['logit'],m(a['rgb']))
                    for cut in ('E0','P1','B','D2','U0'):
                        assert torch.equal(tail(m,a,cut),a['logit'])
                if get:
                    v=read(same_norm(m,n,n))
                    diff=(v-read(n['logit'])).abs()
                    assert diff.mean()<.0001 and diff.max()<.03,(diff.mean(),diff.max())
                    print('GN self-check max,mean',float(diff.max()),float(diff.mean()),flush=True)
            if get:
                for j in range(len(t)):
                    ii=np.flatnonzero(ids[nq:]==j+start)
                    if not len(ii):continue
                    for scale,a in [('n',n),('z',z)]:
                        v,shapes=read_features(a,local[nq+ii],j)
                        if scale not in feats:feats[scale]=np.empty((2*npts,v.shape[1]),np.float32)
                        feats[scale][ii]=v.cpu().numpy()
            if custom is None:gen=predict_blocks(m,t,n,z,mode)
            elif len(custom)==2:gen=custom[1](m,t,verify and start==0)
            else:gen=custom[1](m,t,verify and start==0,groups[start:start+len(t)])
            names,vals=samples(gen,ids,qs,start)
            if allp is None:
                allp=np.empty((len(names),nq),np.float32)
                keys=names
            assert names==keys and np.isfinite(vals).all()
            allp[:,inds]=vals
            if custom is None:del n,z
    recs=[];targets=[]
    for k,vals in zip(keys,allp):
        cr=np.where(r.ok,vals[:npts*5].reshape(-1,5),0)
        bg=vals[npts*5:]
        score=local_scores(r,cr,bg)
        recs.append(dict(tag=tag,domain=row['domain'],uid=uid,arm=k,tiles=len(groups),**score))
        targets.append([cr[:,0],cr.max(1)])
    stuff=dict(targets=np.array(targets),arms=keys,pos=r.pos,neg=neg,dist=dist)
    if get:
        assert all(np.isfinite(v).all() for v in feats.values())
        stuff.update(feats,channels=json.dumps(shapes))
    return recs,stuff

def run(mode,tag,smoke=False,custom=None,deadline=None):
    roster=[r for r in cohort() if r['n']]
    if smoke:roster=roster[:3]
    m=model(tag)
    dest=CACHE/mode/tag
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    rows=[]
    for i,row in enumerate(roster,1):
        if deadline is not None and time.monotonic()>deadline:
            print('Time limit, complete windows cached. No partial aggregate.',flush=True)
            return False
        uid=row['uid']
        path=dest/(uid+'.json')
        if path.exists() and not smoke:
            out=json.loads(path.read_text())
        else:
            out,stuff=evaluate(m,tag,row,mode,verify=i==1,custom=custom)
            if not smoke:
                np.savez(dest/(uid+'.npz'),**stuff)
                tmp=path.with_suffix('.pending')
                tmp.write_text(json.dumps([{k:v.item() if isinstance(v,np.generic) else v for k,v in r.items()} for r in out]))
                tmp.replace(path)
        assert all(r['n']==row['n'] and r['tag']==tag and r['uid']==uid for r in out)
        rows.extend(out)
        if i%10==0 or i in (1,len(roster)):status(start,i,len(roster),mode,tag)
    if not smoke:table(DATA/f'{mode}_{tag}.csv',rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--modes',nargs='+',default=['layers','cuts'],choices=['layers','cuts','confirm','area'])
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    for mode in args.modes:
        for tag in args.tags:run(mode,tag,args.smoke)
