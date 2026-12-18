"""Replay all eligible angular maps in FP32 storage for exact cross-swaps and point audit."""
from common import *
from whole import predict
from itertools import product
import argparse

def exactpath(tag,uid):
    d=CACHE/'float32'/tag
    if (d/f'{uid}.npz').exists():return d/f'{uid}.npz'
    return CACHE/'whole'/tag/f'{uid}.npz'

def recheck(tag):
    audit=[]; model_ref=None
    start=time.monotonic()
    for row in cohort():
        if not row['n']:continue
        uid=row['uid']
        r=Ref(row)
        raw=CACHE/'whole'/tag
        src=json.loads((raw/(uid+'.json')).read_text())
        meta={s['arm']:s for s in src}
        arms=['s1','s1.5']
        with np.load(raw/(uid+'.npz')) as z:
            cr={k:r.nearest_values(z[k].astype(np.float32))[0] for k in arms}
        # All five locations, both cross-swapped and same-scale FP32 cutoffs.
        possible=sum(int((v==float(np.float16(meta[k]['cut']))).sum()) for v,k in product(cr.values(),arms))
        p=CACHE/'float32'/tag/(uid+'.npz')
        if not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            if model_ref is None:model_ref=model(tag)
            x=norm(rgb(uid))
            values={k:r.remap(predict(model_ref,x,s)[0]) for k,s in zip(arms,[1.,1.5])}
            tmp=p.with_suffix('.pending.npz')
            np.savez(tmp,**values)
            tmp.replace(p)
        with np.load(p) as values:
            for k in arms:
                assert values[k].dtype==np.float32
                hits=local_scores(r,*r.nearest_values(values[k]))
                for key in ['cut','D1','D0','auc','D1_5','D1_30']:
                    assert hits[key]==meta[k][key],(uid,k,key,hits[key],meta[k][key])
        audit.append(dict(tag=tag,uid=uid,domain=row['domain'],possible_ties=possible,verified_f32=1))
        if len(audit)%25==0:status(start,len(audit),133,'map replay',tag)
    table(DATA/f'precision_{tag}.csv',audit)
    print(tag,len(audit),'FP32 maps verified, images with possible ties',sum(r['possible_ties']>0 for r in audit))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    for t in ap.parse_args().tags:recheck(t)
