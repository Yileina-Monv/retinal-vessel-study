"""One pooling stage at a time: exchange winner positions within scale, not features."""
from common import *
from paired import collect,tail
from real import sites,patches,read_center
from contrast import residual
from stats import PRIMARY,available,Results,describe,weights,rd
import argparse,pandas as pd
STAGES=['rgb','E0_conv','E0_relu','E0','P0','E1','P1','E2','P2','E3','P3','B','U3','D3','U2','D2','U1','D1','U0','D0','logit']

def held(dest,src,j):
    # Evaluate dest at the (possibly tied) winner locations of src.
    # If the dest also peaks there, leave its maximum unchanged.
    x,y=dest['E'+str(j)],src['E'+str(j)]
    b,c,h,w=x.shape
    def tile(t):
        return F.pixel_unshuffle(t,2).view(b,c,4,h//2,w//2)
    mask=tile(y)==src['P'+str(j)][:,:,None]
    count=mask.sum(2,dtype=torch.float32)
    top=dest['P'+str(j)].float()
    penalty=((top[:,:,None]-tile(x).float())*mask).sum(2)/count
    return (top-penalty).clamp_min_(0).to(x.dtype)

def resume(m,a,j,z):
    skips=[a['E'+str(i)] for i in range(j+1)]
    for i in range(j+1,5):
        z=m.encoders[i](z)
        if i<4:
            skips.append(z)
            z=F.max_pool2d(z,2)
    for k,i in enumerate((3,2,1,0)):
        z=m.decoders[k](torch.cat((m.ups[k](z),skips[i]),1))
    return m.head(z)

def measure(m,t,e,c,b,s,verify):
    org,er=[collect(m,up(v,s)) for v in (t,e)]
    def score(z):
        return read_center(z,(c+.5)*s-.5)-read_center(z,(b+.5)*s-.5)
    values={'original':score(org['logit']),'erase_g':score(er['logit'])}
    for k in STAGES:
        d=org[k].float()-er[k].float()
        values['rms_'+k]=d.square().mean((1,2,3)).sqrt()
    for j in range(4):
        if verify:
            same=held(org,org,j)
            assert torch.equal(same,org['P'+str(j)])
            assert torch.equal(resume(m,org,j,same),org['logit'])
        for label,a,y in [('from_erased',org,er),('from_original',er,org)]:
            z=held(a,y,j)
            if verify:assert (z<=a['P'+str(j)]).all() and (z>=0).all()
            values[label+str(j)]=score(resume(m,a,j,z))
    arr=torch.stack(list(values.values()),1).cpu().numpy()
    assert np.isfinite(arr).all()
    return [dict(zip(values,map(float,r))) for r in arr]

@torch.inference_mode()
def run(tag,deadline):
    m=model(tag);start=time.monotonic()
    sizes={u['uid']:u['scale_px'] for u in cohort()}
    rows=[];folder=CACHE/'pooling'/tag;folder.mkdir(parents=True,exist_ok=True)
    jobs=list(sites('near').items())
    for i,(uid,ps) in enumerate(jobs,1):
        if deadline and time.monotonic()>deadline:return False
        p=folder/(uid+'.json')
        if p.exists():
            rows+=json.loads(p.read_text());continue
        x=norm(rgb(uid));part=[]
        for v in range(0,len(ps),6):
            ls=ps[v:v+6];t,c,d=patches(x,ls)
            b=c+t.new_tensor([[a['bx']-a['cx'],a['by']-a['cy']] for a in ls])
            e=t-residual(t,c,d,sizes[uid])*t.new_tensor([0.,1.,0.])[None,:,None,None]
            for k,s in [('n',1.),('z',1.5)]:
                with torch.autocast('cuda',dtype=torch.float16):
                    result=measure(m,t,e,c,b,s,i==1 and not v)
                for item,desc in zip(result,ls):
                    part.append(dict(uid=uid,domain=desc['domain'],tag=tag,site=desc['site'],scale=k,**item))
        tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(part));tmp.replace(p)
        rows+=part
        if i in [1,127] or i%20==0:status(start,i,len(jobs),'pool',tag)
    table(DATA/f'pooling_{tag}.csv',rows)
    return True

def summary():
    z=Results()
    for tag,d in available('pooling'):
        ref=rd('contrast_'+tag)
        for key in ['original','erase_g']:
            ix=['uid','site','scale']
            diff=d.set_index(ix)[key]-ref[ref.arm==key].set_index(ix).gap
            assert diff.notna().all() and abs(diff).max()<.002
        for ds,g in d.groupby('domain'):
            v=g.groupby(['uid','scale']).mean(numeric_only=True).unstack()
            z.set(tag,ds,'green','logit')
            delta=lambda x:x.z-x.n
            natural=delta(v.original)-delta(v.erase_g)
            z.put('natural',natural)
            for j in range(4):
                a=delta(v['from_erased'+str(j)])-delta(v.erase_g)
                b=delta(v.original)-delta(v['from_original'+str(j)])
                z.put('drop'+str(j),natural,1,a)
                z.put('reverse'+str(j),natural,1,b)
                z.put('avg'+str(j),natural,1,(a+b)/2)
            z.set(tag,ds,'rms','activation')
            for stage in STAGES:
                r=v['rms_'+stage]
                z.put(stage,r.z,1,r.n)
                row=z.rows[-1]
                w=weights(len(r))
                row['zoom_ratio']=row['left']/row['right']
                row['ratio_lo'],row['ratio_hi']=np.quantile((w@r.z.values)/(w@r.n.values),[.025,.975])
    z.save('pooling')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--minutes',type=float)
    ap.add_argument('--summary',action='store_true')
    a=ap.parse_args()
    deadline=time.monotonic()+60*a.minutes if a.minutes else None
    if not a.summary:
        for tag in PRIMARY:
            if not run(tag,deadline):break
    summary()
