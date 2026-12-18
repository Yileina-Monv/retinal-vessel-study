"""Within-photo matched distant controls and haemorrhage-pixel sensitivity tests."""
from common import *
from precision import exactpath
from stats import PRIMARY,rd,Results
from paired import SIDE,HALO,CORE,read,evaluate
import pandas as pd
import argparse

def match(r):
    dist=lambda x:cv2.distanceTransform(x.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    sites=r.pos
    cand=np.argwhere(r.fine&(dist(~r.he)>27))
    if not len(cand):return np.empty((0,2),int),np.empty((0,2),int),{}
    green=r.remap(rgb(r.row['uid'])[:,:,1].copy().astype('f'))/255
    ref=cv2.GaussianBlur(green,(0,0),4)
    frac=cv2.blur(r.v.astype('f'),(17,17))
    w=dist(r.v)>1.2
    def features(p):
        u=tuple(p.T)
        return np.stack([w[u],np.linalg.norm(p-510.,axis=1),ref[u],frac[u],
                         (ref[u]-green[u])/np.maximum(ref[u],4/255)],1)
    x,y=features(sites),features(cand)
    cal=np.array([.5,100.,.08,.1,.05])
    # All controls come from the same photo. Exact bin match on skeletal width.
    d=(x[:,None,:]-y[None,:,:])/cal
    eligible=(abs(d)<=1).all(2)
    loss=np.where(eligible,(d*d).sum(2),np.inf)
    chosen=[]
    for i in np.argsort(eligible.sum(1),kind='stable'):
        j=int(np.argmin(loss[i]))
        if np.isfinite(loss[i,j]):
            chosen.append((i,j));loss[:,j]=np.inf
    if not chosen:return np.empty((0,2),int),np.empty((0,2),int),{}
    a,b=np.array(chosen).T
    assert len(set(a))==len(set(b))==len(a)
    assert np.max(abs((x[a]-y[b])/cal))<=1 and np.array_equal(x[a,0],y[b,0])
    props={}
    for i,feature in enumerate(['width_bin','ecc','level','occupancy','contrast']):
        props['near_'+feature]=x[a,i];props['away_'+feature]=y[b,i]
        props['diff_'+feature]=x[a,i]-y[b,i]
    return sites[a],cand[b],props

def matched():
    pairs=[];counts=[]
    for row in cohort():
        if not row['n']:continue
        r=Ref(row)
        uid=row['uid'];ds=row['domain']
        a,b,props=match(r)
        counts.append(dict(uid=uid,domain=ds,n=len(r.pos),paired=len(a)))
        if not len(a):continue
        q=pd.DataFrame(dict(uid=uid,domain=ds,y=a[:,0],x=a[:,1],away_y=b[:,0],away_x=b[:,1],**props))
        for tag in PRIMARY:
            with np.load(exactpath(tag,uid)) as data:
                for name,s in [('s1','n'),('s1.5','z')]:
                    p=data[name]
                    h=threshold(p[r.neg],row['ring'])
                    for location,idx in [('near',a),('away',b)]:
                        u=tuple((idx[:,None]+CROSS).transpose(2,0,1))
                        v=np.where(r.support[u],p[u],0.)
                        key=tag+'_'+location+'_'+s+'_'
                        q[key+'D1']=(v.max(1)>h).astype(int)
                        q[key+'D0']=(v[:,0]>h).astype(int)
                        q[key+'peak']=v.max(1)
                        q[key+'center']=v[:,0]
        pairs.append(q)
        if len(counts)%30==0:print('location matched',len(counts),flush=True)
    pd.DataFrame(counts).to_csv(DATA/'location_coverage.csv',encoding='utf-8-sig',index=False)
    pd.concat(pairs).to_csv(DATA/'location_pairs.csv',encoding='utf-8-sig',index=False)
    paired_summary()
def paired_summary():
    q=rd('location_pairs')
    z=Results()
    for ds,d in q.groupby('domain'):
        print(ds,'pairs',len(d),'images',d.uid.nunique(),flush=True)
        for k in ['level','contrast','occupancy','width_bin','ecc']:
            m=d.groupby('uid')[['near_'+k,'away_'+k]].mean()
            z.set('both',ds,'balance','level')
            z.put(k,m['near_'+k],1,m['away_'+k])
        g=d.groupby('uid').mean(numeric_only=True)
        for tag in PRIMARY:
            for group,v in [('all',g),('min5',g.loc[d.groupby('uid').size()>=5])]:
                for k in ['D0','D1','center','peak']:
                    z.set(tag,ds,group+'_'+k)
                    def get(loc,s):return v[tag+'_'+loc+'_'+s+'_'+k]
                    for loc in ['near','away']:z.put(loc,get(loc,'z'),100,get(loc,'n'))
                    z.put('difference',get('near','z')-get('near','n'),100,get('away','z')-get('away','n'))
    z.save('location')

def edit_pixels(row):
    # Reconstruct the intervention directly on the native RGB array. Do not touch
    # vessel pixels, uncertain regions or the four-pixel bilinear footprint of any target.
    uid=row['uid'];r=Ref(row);a=rgb(uid)
    h,w=a.shape[:2];px=row['scale_px']
    v,he,valid=np.unpackbits(np.load(CACHE/'native_masks'/(uid+'.npy')),axis=-1,count=w).view(bool)
    assert np.array_equal(r.he,cv2.remap(he.astype('uint8'),r.grid(),None,cv2.INTER_NEAREST)>0)
    idx=r.coords(r.cross).reshape(-1,2)
    base=np.floor(idx).astype(int)
    loc=(base[:,None]+np.array([[0,0],[0,1],[1,0],[1,1]])).reshape(-1,2)
    loc=loc[(loc>=0).all(1)&(loc[:,0]<w)&(loc[:,1]<h)]
    protected=np.zeros((h,w),np.uint8)
    protected[loc[:,1],loc[:,0]]=1
    pool=valid&~v&(a.max(axis=2)>10)
    mask=he&pool&(protected==0)
    yi,xi=np.where(mask)
    assert not (mask&v).any()
    near=cv2.distanceTransform(1-protected,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[mask]<=24*px
    # Weighted surroundings, starting at 8 reference pixels. Lower the sampling
    # resolution of the numerator and denominator together, for a smooth field.
    orig=a[mask].astype('f')
    small=(max(1,w//4),max(1,h//4))
    ref=(pool&~he).astype('f')
    weighted=cv2.resize(np.dstack((ref[...,None]*a,ref)),small,interpolation=cv2.INTER_AREA)
    xy=np.stack([(xi+.5)*small[0]/w-.5,(yi+.5)*small[1]/h-.5],axis=-1).astype('f')
    goal=orig.copy()
    found=np.zeros(len(xi),bool)
    for sigma in [8,24,64,160]:
        if found.all():break
        smoothed=cv2.GaussianBlur(weighted,(0,0),sigma*px/4)
        # OpenCV remap dimensions must remain below 32767.
        values=np.concatenate([cv2.remap(smoothed,x[None],None,cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)[0] for x in np.array_split(xy,1+len(xy)//20000)])
        use=(~found)&(values[:,3]>.01)
        goal[use]=values[use,:3]/values[use,3:4]
        found|=use
    assert found.all()
    blurred=cv2.GaussianBlur(a.astype('f'),(0,0),1.5*px)[mask]
    lift=orig+np.maximum(0,goal-blurred)
    changes={'fill':goal,'bright':lift,'smooth':blurred}
    out={k:np.clip(z,0.,255.)-orig for k,z in changes.items()}
    stats=dict(uid=uid,domain=row['domain'],n=row['n'],he=int(he.sum()),eligible=len(xi),
          proximal=int(near.sum()),avg_delta_green=rate(out['fill'][:,1]),mean_abs_green=rate(abs(out['fill'][:,1])))
    np.savez(CACHE/'he_edit'/(uid+'.npz'),xy=np.stack([yi,xi]),near=near,**out)
    return stats

def prepare():
    (CACHE/'he_edit').mkdir(exist_ok=True,parents=True)
    rows=[]
    for r in cohort():
        if not r['n']:continue
        rows.append(edit_pixels(r))
        if len(rows)%20==0:print('prepared HE changes',len(rows),flush=True)
    table(DATA/'he_inventory.csv',rows)

def boundary():
    """Magnitude of intensity steps introduced at the edge of each intervention."""
    (CACHE/'he_taper_coef').mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in cohort():
        if not r['n']:continue
        uid=r['uid']
        a=rgb(uid)[:,:,1]
        H,W=a.shape
        vv,he,valid=np.unpackbits(np.load(CACHE/'native_masks'/(uid+'.npy')),axis=-1,count=W).view(bool)
        protect=vv.copy()
        ref=Ref(r);q=np.floor(ref.coords(ref.cross).reshape(-1,2)).astype(int)
        for x,y in [(0,0),(1,0),(0,1),(1,1)]:protect[q[:,1]+y,q[:,0]+x]=True
        with np.load(CACHE/'he_edit'/(uid+'.npz')) as z:
            y,x=z['xy'];dg=z['fill'][:,1]
        inside=np.zeros((H,W),bool);inside[y,x]=True
        # Move the half-dose inward, keeping sum of absolute green edits fixed.
        d=cv2.distanceTransform(inside.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[y,x]
        f=np.clip((d.astype(float)-1)/(3*r['scale_px']),0,1)
        f=f*f*(3-2*f)
        avg=np.average(f,weights=abs(dg).astype(float))
        w=np.clip(.5+.5*(f-avg)/max(avg,1-avg),0,1).astype('f')
        assert np.isclose(np.sum(w*abs(dg),dtype=float),.5*np.sum(abs(dg),dtype=float),rtol=1e-6)
        np.save(CACHE/'he_taper_coef'/(uid+'.npy'),w)
        steps=[]
        for dy,dx in CROSS[1:]:
            v,u=y+dy,x+dx
            ok=(v>=0)&(v<H)&(u>=0)&(u<W)
            i=np.flatnonzero(ok)
            i=i[~inside[v[i],u[i]]&valid[v[i],u[i]]]
            gap=a[y[i],x[i]].astype(float)-a[v[i],u[i]]
            steps.append(np.stack((gap,dg[i],protect[v[i],u[i]],w[i]),1))
        gap,shift,protected,amount=np.concatenate(steps).T
        for key,t in [('all',np.ones(len(gap),bool)),('protected',protected==1),('remaining',protected==0)]:
            if not t.any():continue
            rows.append(dict(uid=uid,domain=r['domain'],region=key,count=int(t.sum()),
                      clean=rate(abs(gap[t])),taper=rate(abs(gap[t]+amount[t]*shift[t])),half=rate(abs(gap[t]+.5*shift[t])),fill=rate(abs(gap[t]+shift[t]))))
    table(DATA/'he_boundary.csv',rows)
    out=Results()
    for (ds,k),g in pd.DataFrame(rows).groupby(['domain','region']):
        out.set('both',ds,k,'gray')
        for v in ['half','fill','taper']:out.put(v,g[v],1,g.clean)
    out.save('he_boundary')

def generator(uid,brief=False,taper=False):
    with np.load(CACHE/'he_edit'/(uid+'.npz')) as a:
        y,x=a['xy']
        near=a['near']
        d=np.stack([a[k] for k in ('fill','bright','smooth')])/np.asarray(NORM['std'],dtype='f')/255
    if taper:d[0]*=np.load(CACHE/'he_taper_coef'/(uid+'.npy'))[:,None]
    def forward(m,t,verify,groups):
        assert len(groups)==1
        iy,ix=groups[0]*CORE-HALO
        use=(y>=iy)&(y<iy+SIDE)&(x>=ix)&(x<ix+SIDE)
        if use.any():
            v=torch.as_tensor(d[:,use],device=t.device).transpose(1,2)
            q=torch.as_tensor(near[use],device=t.device)[None]
            yy,xx=y[use]-iy,x[use]-ix
        for s,scale in [('n',1.),('z',1.5)]:
            if taper:
                u=t.clone()
                if use.any():u[0,:,yy,xx]+=v[0]
                yield s+'_taper',read(m(up(u,scale)))
                continue
            base=read(m(up(t,scale)))
            yield s+'_clean',base
            for key in (['fill','half'] if brief else ['fill','half','bright','smooth','near','away']):
                if not use.any():
                    yield s+'_'+key,base
                    continue
                diff={'fill':v[0],'half':.5*v[0],'bright':v[1],'smooth':v[2],
                      'near':v[0]*q,'away':v[0]*(~q)}[key]
                u=t.clone()
                u[0,:,yy,xx]+=diff
                if verify:
                    test=u*t.new_tensor(NORM['std'])[None,:,None,None]+t.new_tensor(NORM['mean'])[None,:,None,None]
                    assert test.min()>-.0001 and test.max()<1.0001
                yield s+'_'+key,read(m(up(u,scale)))
    return forward

@torch.inference_mode()
def test_he(tag,smoke=False,brief=False,deadline=None,taper=False):
    kind='he_taper' if taper else 'he_brief' if brief else 'he_score'
    if taper:orig=rd('he_brief_'+tag).query('edit=="clean"').set_index(['uid','scale']).cut
    m=model(tag);ls=[q for q in cohort() if q['n']];begin=time.monotonic()
    folder=CACHE/kind/tag;folder.mkdir(exist_ok=True,parents=True)
    if smoke:ls=ls[:3]
    rows=[]
    for i,row in enumerate(ls,1):
        if deadline is not None and time.monotonic()>deadline:
            print('Time limit, complete windows cached. No partial aggregate.',flush=True)
            return False
        uid=row['uid'];path=folder/(uid+'.json')
        if path.exists() and not smoke:rows.extend(json.loads(path.read_text()));continue
        out,stuff=evaluate(m,tag,row,kind,i==1,(SIDE,generator(uid,brief,taper),True))
        cuts={a['arm'][0]:a['cut'] for a in out if a['arm'].endswith('_clean')}
        if taper:cuts={s:orig.loc[uid,s] for s in ['n','z']}
        for a,(t,p) in zip(out,stuff['targets']):
            a['scale'],a['edit']=a['arm'].split('_')
            a['unchanged_cut_D1']=rate(p>cuts[a['scale']])
            a['center']=rate(t);a['peak']=rate(p)
            for k in a:
                if isinstance(a[k],np.generic):a[k]=a[k].item()
        if not smoke:
            tmp=path.with_suffix('.pending')
            tmp.write_text(json.dumps(out));tmp.replace(path)
        rows.extend(out)
        if i%20==0 or i in (1,len(ls)):status(begin,i,len(ls),'haemorrhage',tag)
    if not smoke:table(DATA/f'{kind}_{tag}.csv',rows)
def he_summary():
    from stats import available
    z=Results()
    for tag,d in available('he_brief' if any(available('he_brief')) else 'he_score'):
        if (DATA/f'he_taper_{tag}.csv').exists():
            d=pd.concat([d,rd('he_taper_'+tag)],ignore_index=True)
        for ds,g in d.groupby('domain'):
            for k in ['D1','D0','unchanged_cut_D1','auc','fixed_D1','center','peak','center_z','tail_z']:
                unit='logit' if k.endswith('_z') else 'pp'
                s=100 if unit=='pp' else 1
                v=g.pivot(index='uid',columns=['edit','scale'],values=k)
                z.set(tag,ds,k,unit)
                if 'taper' in v:
                    z.put('taper_minus_half',v.taper.z-v.taper.n,s,v.half.z-v.half.n)
                for key in g.edit.unique():
                    z.put(key,v[key].z,s,v[key].n)
                    if key=='clean':continue
                    z.put('loss_'+key,v.clean.z-v.clean.n,s,v[key].z-v[key].n)
                    z.put('change_n_'+key,v[key].n,s,v.clean.n)
                    z.put('change_z_'+key,v[key].z,s,v.clean.z)
                    z.put('abs_delta_'+key,abs((v[key].z-v[key].n)-(v.clean.z-v.clean.n)),s)
    z.save('he_score')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['prepare','run','summary','all','boundary'],default='all')
    ap.add_argument('--tags',nargs='+',default=PRIMARY)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--brief',action='store_true')
    ap.add_argument('--taper',action='store_true')
    ap.add_argument('--minutes',type=float)
    a=ap.parse_args()
    if a.mode in ('prepare','all'):
        matched();prepare()
    if a.mode in ('boundary','all'):boundary()
    if a.mode in ('run','all'):
        deadline=time.monotonic()+a.minutes*60 if a.minutes else None
        for t in a.tags:
            if test_he(t,a.smoke,a.brief,deadline,a.taper) is False:break
    if not a.smoke and a.mode in ('summary','run','all'):
        paired_summary();he_summary()
