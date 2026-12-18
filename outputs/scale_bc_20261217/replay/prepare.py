"""Pool the two authorised corpora without exposing historical split tags to research code."""
import csv,hashlib,io,json,tarfile,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CACHE=ROOT/'.work/scale_bc_20261217'
SRC=CACHE/'source'
ASSET=ROOT/'retinal-vessel-study/data_checks/maples_dr_2026-09-11/archives'
ARC=ROOT/'.work/colab_stagecheck/work'
DATA=HERE/'data'
cv2.setNumThreads(1)
def digest(data):return hashlib.sha256(data).hexdigest()
# Project angle_reference/run_grid.py, original geometry function.
def geometry(rgb,angle):
    cc,_=ndi.label(rgb.max(2)>10,np.ones((3,3),bool))
    field=ndi.binary_fill_holes(cc==1+np.argmax(np.bincount(cc.ravel())[1:]))
    h,w=field.shape
    contours=cv2.findContours(field.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    xy=max(contours,key=cv2.contourArea)[:,0,:]
    px,py=xy.T
    arc=xy[(px>3)&(px<w-4)&(py>3)&(py<h-4)]
    assert len(arc)>150
    center,axes,deg=cv2.fitEllipse(arc.astype("float32"))
    theta=np.deg2rad(deg)
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    norm=(arc-center)@rot/(np.array(axes)/2)
    residual=np.abs(np.linalg.norm(norm,axis=1)-1)
    transform=rot@np.diag(np.asarray(axes)/(angle*20))@rot.T
    y,x=np.mgrid[-510:511,-510:511]
    src=np.dstack((x,y))@transform.T+center
    return field,src.astype("float32"),(x*x+y*y<=450**2),[len(arc),*center,*axes,deg,np.percentile(residual,50),np.percentile(residual,95)]

def image(data,mode='L'):
    with Image.open(io.BytesIO(data)) as im:return np.asarray(im.convert(mode)).copy()

def write_table(path,rows):
    assert len(rows)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def load_sources():
    ids={}
    for f,expected in [(ROOT/'远漏细段实验_20261123/Train.tar','e1d19eb415bea20c9d812276499e1f2b'),
                       (SRC/'RefinedIDRiD_27.tar','47b3e3d51edee912cd05bd61f66307cf')]:
        assert hashlib.md5(f.read_bytes()).hexdigest()==expected
        with tarfile.open(f) as tar:
            imgs={Path(x).stem: x for x in tar.getnames() if '/Images/' in x and x.lower().endswith(('.jpg','.png'))}
            labels={Path(x).stem.removesuffix('_vessel'): x for x in tar.getnames() if '/Labels/' in x and x.endswith('.png')}
            assert imgs.keys()==labels.keys() and not ids.keys()&imgs.keys()
            for key,x in imgs.items():ids[key]=('IDRiD',key,f,x,labels[key])
    assert len(ids)==81
    with zipfile.ZipFile(ASSET/'maples_dr/MAPLES-DR.zip') as z:
        labels={Path(n).stem:n.split('/')[0] for n in z.namelist() if '/Vessels/' in n}
    m={}
    for f in sorted((ASSET/'messidor').glob('Base*.zip')):
        with zipfile.ZipFile(f) as z:
            for x in z.namelist():
                key=Path(x).stem
                if x.lower().endswith(('.tif','.tiff')) and key in labels:
                    assert key not in m
                    m[key]=('MAPLES',key,f,x,labels[key])
    assert len(m)==len(labels)==198
    return sorted(list(ids.values())+list(m.values()),key=lambda t:digest(('BC_v1/'+t[1]).encode()))

def one(item,mask_check=False):
    ds,key,arc,x,y=item
    if ds=='IDRiD':
        with tarfile.open(arc) as tar:
            rgb=image(tar.extractfile(x).read(),'RGB')
            lab=image(tar.extractfile(y).read())
        v,h,valid=(lab==24),(lab==127),(lab>0)
    else:
        with zipfile.ZipFile(arc) as z:rgb=image(z.read(x),'RGB')
        with zipfile.ZipFile(ASSET/'maples_dr/MAPLES-DR.zip') as z:
            def read(k):return image(z.read(f'{y}/{k}/{key}.png'))>0
            v,h=read('Vessels'),read('Hemorrhages')
            valid=~(read('BrightUncertains')|read('RedUncertains'))
    assert v.shape==h.shape==valid.shape==rgb.shape[:2] and v.any()
    rgb_sha=digest(rgb.tobytes())
    uid=digest(('scaleBC-v1/'+rgb_sha).encode())[:12]
    field,coords,roi,geo=geometry(rgb,50 if ds=='IDRiD' else 45)
    if ds=='MAPLES':v &= field
    valid &= field
    # Check against any existing verified image by stem, without passing old partitions through.
    prev=list((ARC/'datasets/maples').glob('*/'+key)) if ds=='MAPLES' else []
    if prev:
        p=prev[0]
        def old(f):return image((p/f).read_bytes())>0
        assert np.array_equal(image((p/'image.tif').read_bytes(),'RGB'),rgb)
        assert np.array_equal(old('vessel.png')&old('fov.png'),v)
        assert np.array_equal(old('lesion.png'),h)
        assert np.array_equal(old('fov.png')&~old('uncertain.png'),valid)
    native=np.packbits(np.stack([v,h,valid]),axis=-1)
    if mask_check:
        with (CACHE/'key.csv').open(encoding='utf-8-sig') as f:
            stored=next(z for z in csv.DictReader(f) if z['uid']==uid)
        assert stored['rgb_sha256']==rgb_sha and stored['masks_sha256']==digest(np.packbits(np.stack([v,h,valid])).tobytes())
    np.save(CACHE/'native_masks'/f'{uid}.npy',native)
    if mask_check:return uid
    def warp(a):return cv2.remap(a.astype('uint8'),coords,None,cv2.INTER_NEAREST)>0
    support=warp(valid)
    scored=support&roi
    vas,he=warp(v),warp(h)
    ring=scored&~he&(ndi.distance_transform_edt(~he)<=9) if he.any() else np.zeros_like(roi)
    sk=skeletonize(vas)
    width=2*ndi.distance_transform_edt(vas)
    thin=sk&(width<=3)
    thick=sk&(width>3)&(width<=6)
    far=scored&~he&~ring
    # Exact affine, keep float64 transform and reproduce the reference float32 grid.
    _,cx,cy,a,b,deg,med,p95=geo
    ang=np.deg2rad(deg)
    rot=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    mat=rot@np.diag(np.array([a,b])/(1000 if ds=='IDRiD' else 900))@rot.T
    aff=np.column_stack([mat,[cx,cy]])
    row=dict(uid=uid,domain=ds,H=rgb.shape[0],W=rgb.shape[1],ring=int(ring.sum()),
             n=int((thin&ring).sum()),mid=int((thick&ring).sum()),far_n=int((thin&far).sum()),
             scale_px=round(float(np.linalg.det(mat)**.5),5),ellipse_p95=round(float(p95),5),
             angular_coverage=round(float(scored.sum()/roi.sum()),5))
    assert row['n']<=row['ring'] and row['scale_px']>0
    np.save(CACHE/'rgb'/f'{uid}.npy',rgb)
    np.savez(CACHE/'truth'/f'{uid}.npz',aff=aff,masks=np.packbits(np.stack(
        [support,scored,vas,he,ring,thin,thick]),axis=-1),field=np.packbits(field,axis=1))
    return row,dict(uid=uid,source_id=key,rgb_sha256=rgb_sha,
                    masks_sha256=digest(np.packbits(np.stack([v,h,valid])).tobytes()),crosscheck=int(bool(prev)))

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--native-only',action='store_true')
    args=ap.parse_args()
    for d in (CACHE/'rgb',CACHE/'truth',CACHE/'native_masks',DATA):d.mkdir(exist_ok=True,parents=True)
    recs=load_sources()
    if args.native_only:
        with ThreadPoolExecutor(max_workers=2) as pool:
            keys=list(pool.map(lambda item:one(item,True),recs))
        assert len(keys)==len(set(keys))==279
        print('Native mask and RGB digests verified',len(keys))
        return
    rows,private=[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(row,pr) in enumerate(pool.map(one,recs),1):
            rows.append(row);private.append(pr)
            if i%25==0:print('pooled',i,flush=True)
    assert len({r['uid'] for r in rows})==len(rows)==279
    assert sum(r['crosscheck'] for r in private)==138
    write_table(CACHE/'key.csv',private)
    write_table(DATA/'cohort.csv',rows)
    for ds in ('IDRiD','MAPLES'):
        g=[r for r in rows if r['domain']==ds]
        print(ds,'images/ring/eligible/points/median',len(g),sum(r['ring']>0 for r in g),
              sum(r['n']>0 for r in g),sum(r['n'] for r in g),np.median([r['n'] for r in g if r['n']]))
    print('Verified all 279 RGB and labels, previous matches',sum(r['crosscheck'] for r in private))
if __name__=='__main__':main()
