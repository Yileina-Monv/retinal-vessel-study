"""Full photograph anchor. Standard overlapping windows at each scale, no GT inputs."""
from common import *
import argparse
from inference import tiled_probability

@torch.inference_mode()
def predict(m,x,scale,batch=4):
    spatial=x.shape[-2:]
    y=up(x[None],scale)[0]
    H,W=y.shape[-2:]
    windows=[(i,j) for i in starts(H,512,256) for j in starts(W,512,256)]
    # Same Gaussian as the archived CPU stitcher, copied intact to device.
    k=(torch.arange(512,dtype=torch.float32)-255.5)/64
    w=torch.exp(-.5*(k[:,None]**2+k[None,:]**2)).clamp_min(.001).cuda()
    a=torch.zeros(H,W,device='cuda');b=torch.zeros_like(a)
    with torch.autocast('cuda',dtype=torch.float16):
        for k in range(0,len(windows),batch):
            pos=windows[k:k+batch]
            tiles=torch.stack([y[:,i:i+512,j:j+512] for i,j in pos])
            pred=m(tiles)[:,0].float().sigmoid()
            for (i,j),v in zip(pos,pred):
                a[i:i+512,j:j+512].add_(v*w)
                b[i:i+512,j:j+512].add_(w)
    p=a/b
    assert torch.isfinite(p).all()
    p=p[None,None]
    back=p if scale==1 else F.interpolate(p,size=spatial,mode='area')
    return back[0,0].cpu().numpy(),p

def packed(rows):
    return [{k:v.item() if isinstance(v,np.generic) else v for k,v in r.items()} for r in rows]
@torch.inference_mode()
def compute(tag,m,row,scales,verify,save):
    uid=row['uid']
    x=norm(rgb(uid));r=Ref(row)
    rows=[];maps={}
    for s in scales:
        img,large=predict(m,x,s)
        if verify and s in (1.,1.5):
            x2=up(x.cpu()[None],s)[0]
            old,_=tiled_probability(m,x2)
            if s>1:
                old=F.interpolate(old[None,None],size=x.shape[-2:],mode='area')[0,0]
            diff=np.abs(img-old.numpy())
            print('reference replay',tag,uid,s,'max,mean',float(diff.max()),float(diff.mean()),flush=True)
            assert diff.mean()<5e-5 and diff.max()<.01
        maps[f's{s:g}']=r.remap(img)
        if s==1.5 and tag in ('I27','M27'):
            # Output interpolation-only counterfactual and direct reading with no area resampling.
            maps['post']=r.remap(F.interpolate(up(torch.as_tensor(native)[None,None],1.5),size=x.shape[-2:],mode='area')[0,0].numpy())
            scale_xy=np.array([large.shape[-1]/x.shape[-1],large.shape[-2]/x.shape[-2]],np.float32)
            coords=(r.grid()+.5)*scale_xy-.5
            maps['direct']=cv2.remap(large[0,0].cpu().numpy(),coords,None,cv2.INTER_LINEAR)
        if s==1:native=img
    for arm,p in maps.items():
        rows.append(dict(tag=tag,domain=row['domain'],uid=uid,arm=arm,**all_scores(r,p)))
    if save:
        d=CACHE/'whole'/tag
        d.mkdir(parents=True,exist_ok=True)
        if tag in ('I27','M27'):
            savekeys={k:v.astype(np.float16) for k,v in maps.items() if k in ('s1','s1.5')}
            np.savez(d/(uid+'.npz'),**savekeys)
        tmp=d/(uid+'.pending')
        tmp.write_text(json.dumps(packed(rows)))
        tmp.replace(d/(uid+'.json'))
    return rows
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27','I28','I29','M28'])
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    roster=cohort()
    if args.smoke:roster=roster[:3]
    print(torch.__version__,torch.cuda.get_device_name(),sha(ROOT/'protocol.md'))
    for tag in args.tags:
        m=model(tag)
        begin=time.monotonic()
        rows=[]
        for i,row in enumerate(roster,1):
            p=CACHE/'whole'/tag/(row['uid']+'.json')
            if p.exists() and not args.smoke:
                out=json.loads(p.read_text())
            else:
                out=compute(tag,m,row,[1.,1.5],i==1 or args.smoke,not args.smoke)
            assert all(r['uid']==row['uid'] and r['tag']==tag and r['n']==row['n'] for r in out)
            rows.extend(out)
            if i%20==0 or i in (1,len(roster)):status(begin,i,len(roster),'whole',tag)
        if not args.smoke:table(DATA/f'whole_{tag}.csv',rows)
        del m
if __name__=='__main__':main()
