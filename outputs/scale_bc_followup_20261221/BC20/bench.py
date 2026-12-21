"""One observation per photo and condition. Run only on the verified GPU."""
from support import *
from paired import evaluate
from real import sites
from common import logit
from gridded import back

ALL=TAGS+['I28','I29','M28']
ORIENT=sites('near')
assert len(ORIENT)==115 and sum(map(len,ORIENT.values()))==806
STEPS={'n':1.,'z':1.5,'h':2.25}
SIDE=384
OLD=TOP/'prior'
ARCH=META/'checkpoints'
def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def site_index(points,ls):
    by={tuple(pt):i for i,pt in enumerate(points)}
    pick=np.array([by[a['y'],a['x']] for a in ls],int)
    assert len(set(pick))==len(pick)
    return pick
def add_points(records,details,ls):
    ids=site_index(details['pos'],ls)
    for a,(cent,peak) in zip(records,details['targets']):
        assert len(cent)==a['n']
        cut=a['cut']
        assert float(np.mean(peak>cut))==a['D1'] and float(np.mean(cent>cut))==a['D0']
        a['sites']=len(ids)
        if len(ids):
            a.update(site_D1=rate(peak[ids]>cut),site_D0=rate(cent[ids]>cut),
                    site_peak_z=rate(logit(peak[ids])),site_center_z=rate(logit(cent[ids])))
def archive(tag,key,uid):
    return ARCH/key/tag/(uid+'.json')
@torch.inference_mode()
def execute(tag,key,build,count,only_oriented=False,store_points=False,smoke=False):
    start=time.monotonic()
    m=model(tag);print(stamp(),'start',tag,key,CONFIG[tag][1],flush=True)
    jobs=[r for r in ROSTER if not only_oriented or r['uid'] in ORIENT]
    if smoke:jobs=[next(r for r in jobs if r['domain']==ds and r['uid'] in ORIENT) for ds in ['IDRiD','MAPLES']]
    obs=[];saved=[];checked=False
    dest=ARCH/key/tag;dest.mkdir(exist_ok=True,parents=True)
    for i,r in enumerate(jobs,1):
        uid=r['uid'];fn=archive(tag,key,uid)
        v=fresh_log(fn) if not smoke else None
        if v is None:
            ls=ORIENT.get(uid,[])
            audit=dict(tag=tag,domain=r['domain'],uid=uid,sites=len(ls))
            custom=build(tag,r,ls,audit)
            entries,z=evaluate(m,tag,r,key,not checked,custom)
            checked=True
            add_points(entries,z,ls)
            assert len(entries)==len(set(z['arms']))==count
            if store_points and not smoke:
                np.savez_compressed(dest/(uid+'.npz'),targets=z['targets'],arms=z['arms'],pick=site_index(z['pos'],ls))
            v=dict(rows=entries,audit=audit)
            if not smoke:cache_rows(fn,v)
        assert len(v['rows'])==count and v['audit']['tag']==tag and uid==v['audit']['uid']
        obs+=v['rows'];saved.append(v['audit'])
        if i==1 or i%10==0 or i==len(jobs):status(start,i,len(jobs),key,tag)
    data=pd.DataFrame(obs)
    assert not data.duplicated(['uid','arm']).any() and data.arm.nunique()==count and len(data)==count*len(jobs)
    testscores(data)
    if not smoke:
        write(data,RAW/f'{key}_{tag}.csv')
        write(pd.DataFrame(saved),RAW/f'{key}_quality_{tag}.csv')
    print(stamp(),'COMPLETE',tag,key,'rows',len(data),'smoke',smoke,flush=True)
    return data
def compare(a,b,label,metrics=('D0','D1','D1_5','D1_30','cut','fixed_D1','peak_z','tail_z','auc')):
    idx=['tag','domain','uid','arm']
    aa=a.set_index(idx).sort_index()
    bb=b.set_index(idx).sort_index()
    assert len(aa)>0 and aa.index.equals(bb.index) and aa.index.is_unique
    info={}
    for k in metrics:
        d=aa[k].astype('float64')-bb[k].astype('float64')
        assert np.isfinite(d).all()
        info[k]=dict(rows=len(aa),mismatch=int((d.abs()>1e-8).sum()),max_abs=float(d.abs().max()),mean_abs=float(d.abs().mean()))
    external=label.startswith('replay_')
    contrasts={}
    for measure in ['D1','D0']:
        q=(aa[measure]-bb[measure]).unstack('arm')
        contrasts[measure]={}
        if set(q)==set('nzh'):
            tests={'nz':q.z-q.n,'zh':q.h-q.z}
        else:
            tests={'sparse':q.S7-q.S0,'dense':q.D7-q.D0,
                   'gap':q.D7-q.D0-q.S7+q.S0}
        for name,v in tests.items():
            for dom,w in v.groupby(level='domain'):
                contrasts[measure][name+'_'+dom]=dict(mean_pp=float(100*w.mean()),images=len(w),
                                     differing=int((w.abs()>1e-8).sum()),max_abs_pp=float(100*w.abs().max()))
    save_audit(label,**info,paired_differences=contrasts,cross_session=external)
    if not external:
        assert info['D1']['mismatch']==0 and info['D0']['mismatch']==0,info
    else:
        # Separate numerical replay audit. No historical outcome is substituted.
        assert np.array_equal(aa['n'].to_numpy(),bb['n'].to_numpy())
        assert np.array_equal(aa['ring'].to_numpy(),bb['ring'].to_numpy())
        assert info['cut']['max_abs']<0.01 and info['peak_z']['max_abs']<.05,info
def getdata(key,tag):
    return csvread(RAW/f'{key}_{tag}.csv')
def scale_base(m,t,check):
    for k,s in STEPS.items():yield k,back(m(up(t,s)),SIDE)
def run_scales(tags=ALL,smoke=False):
    for tag in tags:
        a=execute(tag,'scales',lambda *args:(SIDE,scale_base),3,store_points=True,smoke=smoke)
        if tag in TAGS and not smoke:
            old=csvread(OLD/'sampling'/f'sampler_{tag}.csv')
            old=old[old.arm.str.startswith('b0_raw_')].copy()
            old['arm']=old.arm.str[-1]
            compare(a,old,'replay_scale_'+tag)
if __name__=='__main__':
    run_scales(ALL if '--smoke' not in sys.argv else TAGS,'--smoke' in sys.argv)
    print(stamp(),'END SCALES',flush=True)
