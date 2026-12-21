"""Registered E3 residual and competing partitions. For the verified local or Colab GPU."""
from green19 import *
from paired import batches,samples
from common import CROSS
from scipy.spatial import cKDTree
from photo20 import pack20
from functools import lru_cache
import gc
RADIUS=12
PAIRS=[('tan','normal'),('rot_a','rot_b'),('toward','away'),('inner','outer')]
PARTS=[('core','rim'),('local','remote')]
ARMS=['orig','e','space']+list(itertools.chain.from_iterable(PAIRS+PARTS))
PROF=['z_orig','h_orig','h_e','z_e','z_space','h_space']
LINE=np.arange(-16,17,dtype=float)/4
OFF=np.asarray(sorted([(i,j) for i in range(-3,4) for j in range(-3,4) if 1<i*i+j*j<=9],key=lambda k:k[0]**2+k[1]**2),int)
DISK=np.vstack([CROSS,OFF])
assert len(DISK)==29
HALF=(SIDE-CORE)//2
def anchors(r,ls):
    cent=np.array([[z['cx'],z['cy']] for z in ls],float).reshape(-1,2)
    tang=np.array([[z['tx'],z['ty']] for z in ls],float).reshape(-1,2)
    normal=np.c_[-tang[:,1],tang[:,0]]
    inv=np.linalg.inv(r.aff[:,:2])
    if not len(ls):return cent,tang,normal,normal,inv
    np.testing.assert_allclose(np.linalg.norm(tang,axis=1),1,atol=1.e-5)
    yx=np.array([[z['y'],z['x']] for z in ls],int)
    np.testing.assert_allclose(cent,r.coords(yx),atol=5e-5)
    blood=np.argwhere(r.he)
    assert len(blood)>0
    hit=cKDTree(blood).query(yx)[1]
    lesion=r.coords(blood[hit]).astype(float)-cent
    assert np.all(np.linalg.norm(lesion,axis=1)>1.e-6)
    lesion/=np.linalg.norm(lesion,axis=1,keepdims=True)
    normal=normal/np.linalg.norm(normal@inv.T,axis=1,keepdims=True)
    return cent,tang,normal,lesion,inv
def read_layout(r,A):
    cent,tang,normal,lesion,inv=A
    ang=r.pos[:,None]+DISK[None]
    ok=(ang.min(2)>=0)&(ang.max(2)<1021)
    ang=np.clip(ang,0,1020)
    ok&=r.support[ang[...,0],ang[...,1]]
    assert np.array_equal(ok[:,:5],r.ok)
    disk=r.coords(ang).reshape(-1,2)
    lines=cent[:,None]+normal[:,None]*LINE[None,:,None]
    angular=(lines-r.aff[:,2])@inv.T+510
    ax=np.rint(angular).astype(int)
    lok=(ax.min(2)>=0)&(ax.max(2)<1021)
    ax=np.clip(ax,0,1020)
    lok&=r.support[ax[...,1],ax[...,0]]
    raw=np.vstack([disk,r.coords(r.bg),lines.reshape(-1,2).astype('float32')])[:,::-1]
    assert raw.min()>=0
    tiles=np.floor(raw/CORE).astype(int)
    groups,ids=np.unique(tiles,axis=0,return_inverse=True)
    return groups,ids.reshape(-1),raw-tiles*CORE+HALF,ok,lok.all(1)
def sectors(A,group,w):
    c,t,_,lesion,inv=A
    rng=(np.arange(w)+.5)*SIDE/w-.5
    yi,xi=np.meshgrid(rng,rng,indexing='ij')
    xy=np.column_stack([xi.ravel(),yi.ravel()])+group[::-1]*CORE-HALF
    ds=(xy[:,None]-c[None])@inv.T
    dist=(ds**2).sum(2)
    own=dist.argmin(1)
    d2=dist[np.arange(len(xy)),own]
    ix=np.flatnonzero(d2<=RADIUS**2)
    if not len(ix):return
    own=own[ix];d2=d2[ix]
    vec=xy[ix]-c[own]
    along=(vec*t[own]).sum(1);perp=(vec*np.c_[-t[own,1],t[own,0]]).sum(1)
    band=own*3+(d2>16).astype(int)+(d2>64).astype(int)
    choices=[(band,np.abs(along)>=np.abs(perp)),(band,along*perp>=0),
             (band,((vec*lesion[own]).sum(1)>=0)),(own,d2<=RADIUS**2/2)]
    return ix,choices,d2<=16
def changes(f,spatial,map_,audit,key):
    # Use actual clamped E3 deltas; all groups are nonoverlapping. A doubly empty pair gets 0 in both arms.
    def original(d):return (f.float()+d).clamp_min(0).to(f.dtype)
    full=original(spatial)
    yield 'space',full
    if map_ is None:
        for a,b in PAIRS:yield a,None;yield b,None
        for a,b in PARTS:yield a,None;yield b,'space'
        return
    ix,choices,core=map_
    ix_cuda=torch.as_tensor(ix,device=f.device)
    pos=f.flatten(2)
    alt=full.flatten(2)
    state=pos.index_select(2,ix_cuda).float()
    delta=alt.index_select(2,ix_cuda).float()-state
    energy=delta.square().sum((0,1)).double().cpu().numpy()
    check=[];details=[]
    for (left,right),(grp,side) in zip(PAIRS,choices):
        weights=np.bincount(grp*2+side,weights=energy,minlength=2*(int(grp.max())+1)).reshape(-1,2)
        minimum=weights.min(1)
        coord=side.astype(int)
        mult=np.sqrt(minimum[grp]/np.maximum(weights[grp,coord],1e-20))
        assert mult.max()<=1.0000001
        for label,selector in [(left,side),(right,~side)]:
            factors=torch.as_tensor(mult*selector,device=f.device,dtype=torch.float32)
            val=(state+delta*factors).clamp_min(0).to(f.dtype)
            check.append((val.float()-state).square().sum((0,1)))
            yield label,pos.index_copy(2,ix_cuda,val).view_as(f)
        details.append((left,minimum,grp,weights))
    energy_check=torch.stack(check).double().cpu().numpy()
    for jj,(left,minimum,grp,weights) in enumerate(details):
        m0,m1=[np.sqrt(np.bincount(grp,weights=u,minlength=len(minimum))) for u in energy_check[jj*2:jj*2+2]]
        stat=audit[key+'_'+left]
        if np.any(minimum==0):assert np.all((m0+m1)[minimum==0]==0)
        stat['active']+=int((minimum>0).sum())
        stat['eligible']+=int((weights.max(1)>0).sum())
        stat['l2']+=float(np.sqrt(minimum).sum())
        stat['difference']+=float(abs(m0-m1).sum())
        stat['worst']=max(stat['worst'],float(np.max(abs(m0-m1)/np.maximum(np.sqrt(minimum),1.e-10))))
        stat['before_energy']+=float(weights.sum())
        stat['matched_energy']+=float(2*minimum.sum())
    for (label,other),sel in zip(PARTS,[core,np.ones(len(ix),bool)]):
        if not sel.any():
            yield label,None
            yield other,'space'
        else:
            idx=torch.as_tensor(ix[sel],device=f.device)
            v=pos.index_copy(2,idx,alt.index_select(2,idx))
            u=alt.index_copy(2,idx,pos.index_select(2,idx))
            yield label,v.view_as(f)
            yield other,u.view_as(f)
def generate20(tag,r,ls,A,x,audit):
    before=torch.zeros_like(x[1:2]) if not ls else next(edits(x,ls,r.row['scale_px']))[1:2]
    padded=F.pad(before,(HALF,HALF+CORE,HALF,HALF+CORE))
    for k in 'zh':
        for name,_ in PAIRS:
            audit[k+'_'+name]=dict(active=0,eligible=0,l2=0.,difference=0.,worst=0.,before_energy=0.,matched_energy=0.)
    audit.update(edited=0,tiles=0,inverse=0)
    def generator(m,t,verify,groups):
        assert len(groups)==len(t)==1 and t.shape[-1]==SIDE
        y,x0=groups[0]*CORE
        delta=torch.zeros_like(t)
        delta[:,1:2]=padded[:,y:y+SIDE,x0:x0+SIDE]
        active=bool(torch.any(delta!=0))
        audit['edited']+=int(active);audit['tiles']+=1
        ref={};resp={};pred={}
        for k in 'zh':
            s=STEPS[k];src=up(t,s)
            a=encode(m,src)
            pred[k]=replace(m,a,a['E3'])
            if verify:assert torch.equal(pred[k],back(m(src),SIDE))
            yield k+'_orig',pred[k]
            if active:
                er=encode(m,up(t-delta,s))
                resp[k]=a['E3'].float()-er['E3'].float()
                del er
            ref[k]=a
        if not ls:
            # Only unmodified curves for the six images without any oriented edits.
            return
        check=active and not audit['inverse']
        whole=offsets(ref['z']['E3'],ref['h']['E3'],check)
        if active:
            sig=offsets(resp['z'],resp['h'],check)
            audit['inverse']=1
        for k in 'zh':
            a=ref[k];f=a['E3']
            with torch.autocast('cuda',enabled=False):
                dg=sig[k] if active else torch.zeros_like(whole[k])
                de=whole[k]-dg
                mu=de.mean((2,3),keepdim=True)
                spatial=de-mu
                restored=(f.float()+de).clamp_min(0).to(f.dtype)
                if verify:torch.testing.assert_close(spatial+mu+dg,whole[k],atol=5e-6,rtol=1e-5)
                mapping=sectors(A,groups[0],f.shape[-1])
            yield k+'_e',replace(m,a,restored)
            memo={}
            it=changes(f,spatial,mapping,audit,k)
            while True:
                with torch.autocast('cuda',enabled=False):
                    pair=next(it,None)
                if pair is None:break
                name,vec=pair
                if vec is None:val=pred[k]
                elif type(vec)==str:val=memo[vec]
                else:val=replace(m,a,vec)
                if name=='space':memo[name]=val
                yield k+'_'+name,val
    return generator
@torch.inference_mode()
def measure(m,tag,row,verify):
    uid=row['uid'];r=Ref(row)
    ls=ORIENT.get(uid,[])
    A=anchors(r,ls);x=norm(rgb(uid));pick=site_index(r.pos,ls)
    audit=dict(tag=tag,uid=uid,domain=row['domain'],sites=len(ls))
    gen=generate20(tag,r,ls,A,x,audit)
    groups,ids,local,ok,lok=read_layout(r,A)
    predictions=None
    for start,t in batches(x,groups,1,SIDE):
        ix=np.flatnonzero(ids==start)
        q=torch.tensor(2*(np.round(local[ix,::-1]*32)/32+.5)/SIDE-1,device='cuda',dtype=torch.float32)
        with torch.autocast('cuda',dtype=torch.float16):
            names,vals=samples(gen(m,t,verify and start==0,groups[start:start+1]),ids,[q],start)
        if predictions is None:
            keys=names
            assert len(set(keys))==len(keys)==(2*len(ARMS) if len(ls) else 2)
            predictions=np.full((len(keys),len(local)),np.nan,np.float32)
        assert names==keys and np.isfinite(vals).all()
        predictions[:,ix]=vals
    assert np.isfinite(predictions).all()
    n=len(r.pos);j=n*len(DISK)
    d=np.where(ok[None],predictions[:,:j].reshape(len(keys),n,len(DISK)),0)
    bg=predictions[:,j:j+len(r.bg)]
    line=predictions[:,j+len(r.bg):].reshape(len(keys),len(ls),len(LINE))
    np.testing.assert_allclose(line[:,:,16],d[:,pick,0],rtol=0,atol=2.e-6)
    ts=np.stack([d[:,:,:k].max(2) for k in (1,5,13,29)],axis=1)
    assert (np.diff(ts,axis=1)>=0).all()
    rows=[]
    for i,key in enumerate(keys):
        sc=local_scores(r,d[i,:,:5],bg[i])
        sc.update(D2=rate(ts[i,2]>sc['cut']),D3=rate(ts[i,3]>sc['cut']))
        rows.append(dict(tag=tag,uid=uid,arm=key,tiles=len(groups),domain=row['domain'],**sc))
    add_points(rows,dict(pos=r.pos,targets=ts[:,:2]),ls)
    for row_,v in zip(rows,ts):
        if len(ls):
            row_.update(site_D2=rate(v[2,pick]>row_['cut']),site_D3=rate(v[3,pick]>row_['cut']))
    prof=[k for k in PROF if k in keys]
    data=dict(arms=keys,pick=pick,targets=ts,pos=r.pos.astype(np.int16),profiles=prof,line=line[[keys.index(k) for k in prof]],
              line_ok=lok,line_ticks=LINE,grid_disk=DISK,valid=ok)
    n_top=min(len(r.bg),1+int(row['ring'])*15//1000)
    data['bg_top']=np.sort(np.partition(bg,-n_top,axis=1)[:,-n_top:],axis=1)
    if len(ls):
        assert audit['inverse']==1
        for k in 'zh':
            for name,_ in PAIRS:
                q=audit[k+'_'+name]
                assert q['l2']>0 and q['difference']/q['l2']<.003,(uid,k,name,q)
    return dict(rows=rows,audit=audit),data
def run(tag,smoke=False):
    m=model(tag);start=time.monotonic();print(stamp(),'START space',tag,'smoke',smoke,flush=True)
    folder=ARCH/'space20'/tag;folder.mkdir(parents=True,exist_ok=True)
    jobs=ROSTER
    if smoke:
        jobs=[next(r for r in jobs if r['domain']==ds and r['uid'] in ORIENT) for ds in ('IDRiD','MAPLES')]+[next(r for r in jobs if r['uid'] not in ORIENT)]
    records=[];aud=[];checked=False
    for i,r in enumerate(jobs,1):
        uid=r['uid']
        fn=folder/(uid+'.json')
        v=fresh_log(fn) if not smoke else None
        if v is None:
            v,a=measure(m,tag,r,not checked)
            checked=True
            if not smoke:
                np.savez_compressed(folder/(uid+'.npz'),**a)
                cache_rows(fn,v)
        assert v['audit']['tag']==tag and v['audit']['uid']==uid
        records+=v['rows']
        aud.append(pd.json_normalize(v['audit']))
        if smoke or i==1 or i%10==0 or i==len(jobs):
            print(stamp(),tag,i,len(jobs),'elapsed',round(time.monotonic()-start,1),'maxGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    data=pd.DataFrame(records)
    testscores(data)
    assert not data.duplicated(['uid','arm']).any()
    if not smoke:
        assert len(data)==115*len(ARMS)*2+12
        write(data,RAW/f'space20_{tag}.csv')
        write(pd.concat(aud,ignore_index=True),RAW/f'space20_quality_{tag}.csv')
        pack20(list(folder.glob('*.json'))+list(folder.glob('*.npz')),META,'space20_'+tag)
    print(stamp(),'COMPLETE space20',tag,'smoke',smoke,len(data),flush=True)
    del m
    gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    if '--smoke' in sys.argv:run('I27',True)
    for tag in ALL if '--all' in sys.argv else [t for t in sys.argv if t in ALL]:run(tag)
    print(stamp(),'END space20')
