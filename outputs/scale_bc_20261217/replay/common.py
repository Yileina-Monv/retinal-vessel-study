"""Shared frozen inference, pooled identifiers and angular measurements. No partition fields."""
import os,sys,time,json,csv,hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CACHE=ROOT/'.work/scale_bc_20261217'
RUN=HERE
ARC=ROOT/'.work/colab_stagecheck/work'
DATA=HERE/'data'
from model import UNet
from inference import starts
os.environ.setdefault('MPLCONFIGDIR',str(CACHE/'plotcache'))
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
NORM=json.loads((RUN/'normalization.json').read_text())
CONFIG={
    'F0':(ARC/'init/m0.pt','8bce5b8f47c7fe43d553d4467adc46f5387eade014265b7a6a6f4b5211e67d79'),
    'I27':(ARC/'unet-idrid/state_dict.pt','429bfdfd9bf80adc96b38a6201d34400520c4834bd6ed42ab14bdee83b67d20d'),
    'I28':(CACHE/'source/I28_fold1.pt','d8f28ad1b1bf957b88ea2c0dfaa20b6bbd9612d06b9f2a82758ee53d06be54b5'),
    'I29':(CACHE/'source/I29_fold2.pt','44d2db15a4d99c5a01a9c1eda62487908e53b173e90fabf18e02c80768a4c652'),
    'M27':(ARC/'unet-maples-2027/state_dict.pt','e2f071c31cbf5658cf3c6d87c3cd99257140c63a54487ad3facb628b975dfdb1'),
    'M28':(ARC/'unet-maples-2028/state_dict.pt','524aea58645c09c32b201f78996700a4fef72e38ea9235efd5defeac1b8b0caa')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def model(tag,device='cuda'):
    path,expected=CONFIG[tag]
    assert sha(path)==expected
    m=UNet()
    state=torch.load(path,map_location='cpu',weights_only=True)
    m.load_state_dict(state.get('model',state),strict=True)
    assert sum(p.numel() for p in m.parameters())==7763041
    return m.eval().to(device)
def cohort():
    rows=list(csv.DictReader((DATA/'cohort.csv').open(encoding='utf-8-sig')))
    assert len(rows)==len({r['uid'] for r in rows})==279
    return [{k:(v if k in ('uid','domain') else float(v) if '.' in v else int(v)) for k,v in r.items()} for r in rows]
def rgb(uid):return np.load(CACHE/'rgb'/(uid+'.npy'))
def norm(a,device='cuda'):
    x=torch.as_tensor(a,device=device).permute(2,0,1)
    return ((x/255.-x.new_tensor(NORM['mean'],dtype=torch.float32)[:,None,None])/x.new_tensor(NORM['std'],dtype=torch.float32)[:,None,None])*(x.amax(0)>10)[None]
def up(x,s):
    if s==1:return x
    return F.interpolate(x,size=(round(x.shape[-2]*s),round(x.shape[-1]*s)),mode='bilinear',align_corners=False)
def table(path,rows):
    if not len(rows):raise ValueError('empty')
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.pending')
    with temp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
    temp.replace(path)
def workseed(uid,tag=''):
    return int(hashlib.sha256((uid+tag).encode()).hexdigest()[:8],16)
AX=np.arange(-510,511,dtype=np.float64)
ANG=np.stack(np.meshgrid(AX,AX),-1)
CROSS=np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1]],dtype=np.int32)
class Ref:
    def __init__(self,row):
        self.row=row
        with np.load(CACHE/'truth'/(row['uid']+'.npz')) as z:
            self.aff=z['aff']
            self.support,self.scored,self.v,self.he,self.ring,self.thin,self.mid=np.unpackbits(z['masks'],axis=-1,count=1021).view(bool)
        self.near=self.ring&self.thin
        self.neg=self.ring&~self.v
        self.far=self.scored&~self.ring&~self.he
        self.fine=self.thin&self.far
        self.pos=np.argwhere(self.near)
        self.bg=np.argwhere(self.neg)
        assert len(self.pos)==row['n'] and self.ring.sum()==row['ring']
        self.cross=self.pos[:,None]+CROSS[None]
        self.ok=self.support[tuple(self.cross.transpose(2,0,1))]
        self.midpos=np.argwhere(self.ring&self.mid)
        self._grid=None
    def coords(self,yx):
        return ((yx[...,::-1].astype(float)-510.)@self.aff[:,:2].T+self.aff[:,2]).astype('float32')
    def grid(self):
        if self._grid is None:self._grid=(ANG@self.aff[:,:2].T+self.aff[:,2]).astype('float32')
        return self._grid
    def remap(self,p):
        return cv2.remap(p,self.grid(),None,cv2.INTER_LINEAR)
    def nearest_values(self,pr):
        p=pr[tuple(self.cross.transpose(2,0,1))]
        bg=pr[self.neg]
        return np.where(self.ok,p,0),bg
def rate(v):return float(np.mean(v)) if v.size else np.nan
def auc(pos,neg):
    if not len(pos) or not len(neg):return np.nan
    b=np.sort(neg)
    return float((np.searchsorted(b,pos,'left')+np.searchsorted(b,pos,'right')).mean()/(2*len(b)))
def threshold(bg,nring,budget=15):
    k=(budget*int(nring))//1000
    return float(np.partition(bg,-k-1)[-k-1]) if k<len(bg) else -1.
def logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p))
def local_scores(r,cross,bg,from_logits=False):
    assert cross.shape==(len(r.pos),5) and len(bg)==len(r.bg)
    assert np.isfinite(bg).all() and np.isfinite(cross).all()
    center=cross[:,0]
    peak=cross.max(1)
    nring=r.row['ring']
    b=threshold(bg,nring)
    assert (bg>b).sum()*1000<=nring*15
    z=0 if from_logits else .5
    f=lambda x:x if from_logits else logit(x)
    result=dict(n=len(center),ring=nring,neg=len(bg),D1=rate(peak>b),D0=rate(center>b),
                auc=auc(center,bg),cut=b,used_fp=int((bg>b).sum()),fixed_D1=rate(peak>=z),
                fixed_D0=rate(center>=z),fixed_fp=1000*float((bg>=z).sum())/nring if nring else np.nan,
                center_z=rate(f(center)),peak_z=rate(f(peak)),tail_z=float(f(b)) if b>=0 or from_logits else np.nan,
                mean_bg_z=rate(f(bg)))
    for k in [5,30]:
        t=threshold(bg,nring,k)
        result['D1_'+str(k)]=rate(peak>t)
    return result
def all_scores(r,p):
    import scipy.ndimage as ndi
    c,b=r.nearest_values(p)
    out=local_scores(r,c,b)
    mask=p>=.5
    correct=mask&r.v&r.scored
    fp=(mask&r.scored&~r.v).sum()
    tp=correct.sum()
    far=r.far&r.v
    dil=cv2.dilate(np.where(r.support,p,0).astype('float32'),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    assert np.array_equal(dil[r.near],c.max(1))
    farcut=threshold(p[r.far&~r.v],r.far.sum())
    out.update(dice=2*tp/(tp+fp+(r.scored&r.v).sum()),far_recall=rate(mask[far]),
            far_D1=rate(dil[r.fine]>farcut),far_D0=rate(p[r.fine]>farcut),
            mid_D1=rate(dil[r.ring&r.mid]>out['cut']),mid_D0=rate(p[r.ring&r.mid]>out['cut']),
            far_mid_D1=rate(dil[r.far&r.mid]>farcut),far_fpr=1000*float((mask&r.far&~r.v).sum())/r.far.sum())
    return out
def status(start,i,total,*msg):
    print(' '.join(map(str,msg)),i,'/',total,'wall_s',round(time.monotonic()-start,1),'peak_MB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
