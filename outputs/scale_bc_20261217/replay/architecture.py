"""Measure the same paired feature probe on FIVES and frozen random networks."""
from common import *
from paired import SIDE,layout,batches,collect,read_features
import argparse

@torch.inference_mode()
def load_net(tag):
    if tag.startswith('R'):
        torch.manual_seed(202612170+int(tag[1:]))
        return UNet().eval().cuda()
    return model(tag)

@torch.inference_mode()
def run(tag,smoke=False):
    m=load_net(tag)
    dest=CACHE/'layers'/tag
    dest.mkdir(exist_ok=True,parents=True)
    roster=[r for r in cohort() if r['n']]
    start=time.monotonic()
    if smoke:roster=roster[:3]
    for i,row in enumerate(roster,1):
        uid=row['uid']
        path=dest/(uid+'.npz')
        if not smoke and path.exists():continue
        r=Ref(row)
        groups,ids,local,nq,dist,neg=layout(r,True)
        used,idx=np.unique(ids[nq:],return_inverse=True)
        feats={}
        x=norm(rgb(uid))
        for begin,t in batches(x,groups[used],2):
            for scale,view in [('n',t),('z',up(t,1.5))]:
                with torch.autocast('cuda',dtype=torch.float16):
                    states=collect(m,view)
                    for b in range(len(t)):
                        ii=np.flatnonzero(idx==b+begin)
                        v,shapes=read_features(states,local[nq+ii],b)
                        if scale not in feats:feats[scale]=np.full((len(idx),v.shape[1]),np.nan,np.float32)
                        feats[scale][ii]=v.cpu().numpy()
                    del states
        assert all(np.isfinite(v).all() for v in feats.values())
        with np.load(CACHE/'layers/I27'/(uid+'.npz')) as prev:
            assert np.array_equal(r.pos,prev['pos']) and np.array_equal(neg,prev['neg'])
            for key in ['n','z']:
                np.testing.assert_allclose(feats[key][:,:3],prev[key][:,:3],atol=2e-5)
                if tag=='I27':
                    err=abs(feats[key]-prev[key])
                    print('feature replay',uid,key,err.mean(),err.max())
                    assert err.mean()<.001
        if not smoke:
            assert tag in ('R1','R2','R3','F0')
            tmp=path.with_suffix('.pending.npz')
            np.savez(tmp,pos=r.pos,neg=neg,dist=dist,channels=json.dumps(shapes),**feats)
            tmp.replace(path)
        if i in (1,len(roster)) or i%30==0:status(start,i,len(roster),'frozen',tag)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['F0','R1','R2','R3'])
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    for tag in a.tags:run(tag,a.smoke)
