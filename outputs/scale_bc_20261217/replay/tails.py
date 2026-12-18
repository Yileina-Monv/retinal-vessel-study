"""Separate the moving signal, background tail and spatial context on cached paired maps."""
from common import *
import math,itertools,argparse
def attribution(t0,t1,b0,b1,k,group):
    # Two background groups (rim and remainder) plus the signal, over all 3! orders.
    H={};out=np.zeros(3)
    for mask in range(8):
        neg=np.where(np.where(group,mask&2,mask&4),b1,b0)
        h=np.partition(neg,-k-1)[-k-1]
        H[mask]=rate((t1 if mask&1 else t0)>h)
    for i in range(3):
        for mask in range(8):
            if not mask&(1<<i):
                out[i]+=(H[mask+(1<<i)]-H[mask])/(3*math.comb(2,mask.bit_count()))
    assert abs(out.sum()-(H[7]-H[0]))<1e-8
    # Grouping background first gives a separate, simpler two-factor decomposition.
    pos=.5*(H[1]-H[0]+H[7]-H[6])
    return dict(delta=H[7]-H[0],target=pos,tail=H[7]-H[0]-pos,signal3=out[0],rim3=out[1],other3=out[2])
def calc(tag):
    out=[];edges=[];points=[];replay=[]
    for row in cohort():
        if not row['n']:continue
        uid=row['uid']
        r=Ref(row)
        d=CACHE/'whole'/tag
        meta={a['arm']:a for a in json.loads((d/(uid+'.json')).read_text())}
        from precision import exactpath
        with np.load(exactpath(tag,uid)) as z:
            native,zoom=[z[k].astype(np.float32) for k in ['s1','s1.5']]
        negdist=cv2.distanceTransform((~r.v).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[r.neg]
        rim=negdist<1.5
        bg0,bg1=native[r.neg],zoom[r.neg]
        k=15*int(row['ring'])//1000
        assert min(len(bg0),len(bg1))>k
        v0,v1=r.nearest_values(native)[0],r.nearest_values(zoom)[0]
        t0,t1=v0.max(1),v1.max(1)
        cut0,cut1=threshold(bg0,row['ring']),threshold(bg1,row['ring'])
        idr=dict(uid=uid,domain=row['domain'],tag=tag,n=row['n'])
        # An alternate scale for the score swap, monotone within each image, common reference = far background.
        fr=r.far&~r.v
        f0,f1=logit(native[fr][::13]),logit(zoom[fr][::13])
        for metric,u0,u1 in [('D1',t0,t1),('D0',v0[:,0],v1[:,0])]:
            raw=attribution(u0,u1,bg0,bg1,k,rim)
            adj=attribution((logit(u0)-f0.mean())/f0.std(),(logit(u1)-f1.mean())/f1.std(),
                            (logit(bg0)-f0.mean())/f0.std(),(logit(bg1)-f1.mean())/f1.std(),k,rim)
            exact=meta['s1.5'][metric]-meta['s1'][metric]
            out.append(dict(**idr,metric=metric,**raw,adj_target=adj['target'],adj_tail=adj['tail'],
                            exact=exact,rounding=raw['delta']-exact))
        def details(t,cr,b,ct):
            hits=t>ct
            # Keep background count and class proportions visible, including small rings.
            return dict(hits=int(hits.sum()),d1=rate(hits),d0=rate(cr[:,0]>ct),edge_frac=rate(rim),
                        edge_of_fp=rate(rim[b>ct]),n_fp=int((b>ct).sum()),
                        rim_fixed=int(((b>=.5)&rim).sum())*1000/row['ring'],
                        other_fixed=int(((b>=.5)&~rim).sum())*1000/row['ring'],
                        rim_auc=auc(cr[:,0],b[rim]),other_auc=auc(cr[:,0],b[~rim]),
                        signal_z=rate(logit(t)),center_z=rate(logit(cr[:,0])),tail_z=float(logit(ct)),
                        rim_avg_z=rate(logit(b[rim])),other_avg_z=rate(logit(b[~rim])),
                        rim_q_z=float(logit(np.quantile(b[rim],.985))) if rim.any() else np.nan,
                        other_q_z=float(logit(np.quantile(b[~rim],.985))) if (~rim).any() else np.nan,
                        d1_rim=rate(t>threshold(b[rim],rim.sum())) if rim.any() else np.nan,
                        d1_other=rate(t>threshold(b[~rim],(~rim).sum())) if (~rim).any() else np.nan)
        for arm,args in [('s1',(t0,v0,bg0,cut0)),('s1.5',(t1,v1,bg1,cut1))]:
            edges.append(dict(**idr,arm=arm,**details(*args)))
        near_width=cv2.distanceTransform(r.v.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[r.near]*2
        green=r.remap(rgb(uid)[:,:,1].copy().astype('float32'))
        local=cv2.GaussianBlur(green,(0,0),4)
        contrast=(local-green)/np.maximum(local,4)
        for j,(a,b) in enumerate(r.pos):
            points.append(dict(**idr,y=a,x=b,W=near_width[j],contrast=contrast[a,b],
                          native=v0[j,0],zoom=v1[j,0],npeak=t0[j],zpeak=t1[j],tn=cut0,tz=cut1,
                          dn=int(t0[j]>cut0),dz=int(t1[j]>cut1),d0n=int(v0[j,0]>cut0),d0z=int(v1[j,0]>cut1)))
    table(DATA/f'attribution_{tag}.csv',out)
    table(DATA/f'edges_{tag}.csv',edges)
    table(DATA/f'points_{tag}.csv',points)
    for ds in ('IDRiD','MAPLES'):
        g=[a for a in out if a['domain']==ds and a['metric']=='D1']
        print(tag,ds,len(g),'pp', {k:round(np.mean([a[k] for a in g])*100,3) for k in list(g[0])[5:]})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    for t in ap.parse_args().tags:calc(t)
