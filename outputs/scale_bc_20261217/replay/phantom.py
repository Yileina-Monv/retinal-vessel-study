"""On each real background, independently set input-grid stripe width, length and contrast."""
from common import *
import argparse
S=192
WIDTHS=[.8,1.2,1.8,2.7,4.05,6.075,9.1125]
CONTRAST=[.12,.26]

def background(row):
    x=rgb(row['uid'])
    rng=np.random.default_rng(workseed(row['uid'],'stripe'))
    for _ in range(100):
        dy,dx=rng.uniform(-.18,.18,2)
        i,j=int((.5+dy)*len(x)),int((.5+dx)*x.shape[1])
        patch=x[i-S//2:i+S//2,j-S//2:j+S//2]
        if patch.shape[:2]==(S,S) and np.percentile(patch[80:112,80:112,1],25)>18:break
    a=rng.uniform(0,np.pi)
    return patch,np.cos(a),np.sin(a),i,j

def grid(s,cs,sn):
    n=round(s*S)
    vals=torch.arange(n,device='cuda',dtype=torch.float32)-(n-1)/2
    x,y=torch.meshgrid(vals,vals,indexing='xy')
    l=x*cs[:,None,None]+y*sn[:,None,None]
    w=y*cs[:,None,None]-x*sn[:,None,None]
    return l,w
def stripe(x,d,grid,width,length,c):
    along,across=grid
    profile=torch.exp((-4*np.log(2)/width**2)*across.square())*torch.sigmoid((length/2-along.abs())/1.25)
    return torch.maximum(x-d*c*profile[:,None],x.new_tensor([(-a/b) for a,b in zip(NORM['mean'],NORM['std'])])[None,:,None,None])
def profile_value(z,cs,sn):
    # Area-averaged 9 central samples in the tangential direction, flanks 6 px away.
    t=torch.arange(-4.,5.,device='cuda')[None,None,:]
    v=t.new_tensor([0.,-6.,6.])[None,:,None]
    x=t*cs[:,None,None]-v*sn[:,None,None]
    y=t*sn[:,None,None]+v*cs[:,None,None]
    grid=torch.stack([x,y],-1)*2/z.shape[-1]
    a=F.grid_sample(z.float(),grid,align_corners=False)[:,0]
    return torch.stack([a[:,0].mean(1),a[:,0].sigmoid().mean(1),a[:,1:].mean((1,2))],1)

@torch.inference_mode()
def run(tag,smoke=False,measured=False):
    m=model(tag);rows=cohort();summary=[]
    if smoke:rows=rows[:8]
    start=time.monotonic()
    for i in range(0,len(rows),8):
        group=rows[i:i+8]
        backgrounds=[background(r) for r in group]
        patches,cs,sn,ii,jj=zip(*backgrounds)
        base=torch.stack([norm(patch) for patch in patches])
        cs,sn=[torch.tensor(t,dtype=torch.float32,device='cuda') for t in (cs,sn)]
        avg=base[:,:,80:112,80:112].mean((2,3))
        white=avg.new_tensor(NORM['mean'])/avg.new_tensor(NORM['std'])
        d=(avg+white)*avg.new_tensor([.42,1.,.63])
        d=d[:,:,None,None]
        grids={s:grid(s,cs,sn) for s in [1,1.5]}
        configs={}
        def evaluate(image,key):
            with torch.autocast('cuda',dtype=torch.float16):
                z=m(image)
            configs[key]=profile_value(z,cs,sn)
        if measured:
            evaluate(base,(1.,'none',0.,0.))
            evaluate(up(base,1.5),(1.5,'none',0.,0.))
            for c in [.03,.06,.09,.12,.18,.26]:
                for w in [1.2,2.,3.,4.,5.,6.,8.]:
                    painted=stripe(base,d,grids[1],w,40,c)
                    evaluate(painted,(1.,'painted',w,c))
                    evaluate(up(painted,1.5),(1.5,'painted',w,c))
        for s in (() if measured else (1.,1.5)):
            x=up(base,s)
            evaluate(x,(s,'none',0,0))
            for c in CONTRAST:
                for w in WIDTHS:
                    evaluate(stripe(x,d,grids[s],w,40,c),(s,'fixed',w,c))
                for w in [1.2,2.7]:
                    evaluate(stripe(x,d,grids[s],w,60,c),(s,'long',w,c))
                    evaluate(stripe(x,d,grids[s],w*1.5,40,c/1.5),(s,'mass',w,c))
                    if s==1.5:
                        evaluate(stripe(x,d,grids[s],w*1.5,60,c),(s,'both',w,c))
                        evaluate(up(stripe(base,d,grids[1],w,40,c),s),(s,'actual',w,c))
            evaluate(stripe(x,d,grids[s],1.2,40,-.26),(s,'bright',1.2,.26))
        profile=torch.stack(list(configs.values())).cpu().numpy()
        for (s,arm,width,c),a in zip(configs,profile):
            null=profile[list(configs).index((s,'none',0,0))]
            for j,row in enumerate(group):
                z,p,side=a[j]
                dz,dp,ds=a[j]-null[j]
                summary.append(dict(tag=tag,domain=row['domain'],uid=row['uid'],cy=ii[j],cx=jj[j],scale=s,
                     arm=arm,width=width,contrast=c,z=z,p=p,side=side,dz=dz,dp=dp,dmargin=dz-ds))
        if i%64==0 or i+8>=len(rows):status(start,min(i+8,len(rows)),len(rows),'stripe',tag)
    if not smoke:table(DATA/(('measured_' if measured else 'stripes_')+tag+'.csv'),summary)
    else:print('shapes',len(summary),len(configs),'finite',all(np.isfinite(x['z']) for x in summary))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--measured',action='store_true')
    args=ap.parse_args()
    for tag in args.tags:run(tag,args.smoke,args.measured)
