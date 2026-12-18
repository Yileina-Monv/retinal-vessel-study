"""Compare two-scale probability averaging with zoom, on fixed photo-level supports."""
from common import *
from precision import exactpath
from stats import Results,PRIMARY,rd
import pandas as pd

def pct(a,b):
    # Tied background values receive the same average rank. Monotone, not strictly so.
    b=np.sort(b)
    return (np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/(2.*len(b))

def evaluate_pair(r,a,b):
    n=r.row['ring']
    (u,p),(v,q)=[r.nearest_values(y) for y in (a,b)]
    tn,tz=threshold(p,n),threshold(q,n)
    # A symmetric set: difficult background cells from either scale, kept fixed.
    top=[y>np.partition(y,-k-1)[-k-1] for y in (p,q) for k in [int(.03*len(y))]]
    common=top[0]|top[1]
    both=top[0]&top[1]
    assert common.any()
    out=[]
    for kind,f,x in [('prob',(u+v)/2,(p+q)/2),
                     ('rank',(pct(u,p)+pct(v,q))/2,(pct(p,p)+pct(q,q))/2)]:
        c=threshold(x,n)
        assert (x>c).sum()*1000<=n*15
        for metric,agg in [('D1',lambda v:v.max(1)),('D0',lambda v:v[:,0])]:
            s,z,m=map(agg,(u,v,f))
            orig,zoom,fusion=s>tn,z>tz,m>c
            pieces=dict(lost_zoom=rate(~orig&zoom&~fusion),lost_both=rate(orig&zoom&~fusion),
                        gained_native=rate(orig&~zoom&fusion),gained_neither=rate(~orig&~zoom&fusion))
            val=rate(zoom)-rate(fusion)
            assert abs(val-(pieces['lost_zoom']+pieces['lost_both']-pieces['gained_native']-pieces['gained_neither']))<1e-10
            out.append(dict(kind=kind,metric=metric,native=rate(orig),zoom=rate(zoom),fusion=rate(fusion),
                         gap=val,fp=int((x>c).sum()),cut=c,**pieces,
                         hard_overlap=both.sum()/common.sum(),hard_n=auc(s,p[common]),hard_z=auc(z,q[common]),
                         rest_n=auc(s,p[~common]),rest_z=auc(z,q[~common])))
    return out

def analysis():
    q=rd('fusion')
    z=Results()
    for (tag,domain,kind,metric),d in q.groupby(['tag','domain','kind','metric']):
        v=d.set_index('uid')
        z.set(tag,domain,metric+'_'+kind)
        for k in ['native','zoom','fusion','lost_zoom','lost_both','gained_native','gained_neither','hard_overlap']:
            z.put(k,v[k],100)
        z.put('zoom_minus_mix',v.zoom,100,v.fusion)
        z.put('mix_minus_native',v.fusion,100,v.native)
        z.put('hard_shift',v.hard_z,100,v.hard_n)
        z.put('rest_shift',v.rest_z,100,v.rest_n)
        h=v.loc[v.n>=5]
        z.put('zoom_minus_mix_min5',h.zoom,100,h.fusion)
    z.save('fusion')

if __name__=='__main__':
    rows=[]
    for tag in PRIMARY:
        for r in cohort():
            if not r['n']:continue
            uid=r['uid']
            with np.load(exactpath(tag,uid)) as v:
                assert v['s1'].dtype==v['s1.5'].dtype==np.float32
                for row in evaluate_pair(Ref(r),v['s1'],v['s1.5']):
                    rows.append(dict(tag=tag,domain=r['domain'],uid=uid,n=r['n'],**row))
        print('paired maps',tag,len(rows),flush=True)
    table(DATA/'fusion.csv',rows)
    analysis()
