"""Verify source archives, image-level correspondence and rebuilt caches without changing them.
Use without -O. --full also checks the 23 original Drive files and Colab runner manifest.
No credentials, network, unpacking or pickle required.
"""
import csv, io, json, tarfile, hashlib, argparse, zipfile
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
from stage import ROOT, ARC, META, drive, HERE, sha

PR='eb5d91efeb36bed8b55372d8a0d4ddf570fd04b1'
A=ROOT/'available219'
CACHE=A/'.work/scale_bc_20261217'
DATA=A/'replay/data'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def hash_file(p,algo='sha256'):
    with p.open('rb') as f:return hashlib.file_digest(f,algo).hexdigest()
def im(b,mode='L'):
    with Image.open(io.BytesIO(b)) as p:return np.array(p.convert(mode))
def flat(x):
    return sha(np.packbits(x).tobytes())
def check_sources(full):
    with zipfile.ZipFile(HERE/'pr26_public.zip') as z:
        assert z.comment.decode()==PR
        hits=[]
        for f in z.namelist():
            if f.endswith('/'):continue
            name=f.removeprefix('outputs/scale_bc_20261217/')
            assert f!=name and z.read(f)==(ROOT/'reference'/name).read_bytes(),f
            hits.append(name)
        assert len(set(hits))==len(hits)>50
    m=json.loads((HERE/'verified_weights.json').read_text('utf8'))
    assert set(m)==set('F0 I27 I28 I29 M27 M28'.split())
    config=(ROOT/'reference/replay/common.py').read_text('utf8')
    for tag,d in m.items():
        p=ROOT/d['path']
        assert p.stat().st_size==d['bytes'] and hash_file(p)==d['sha256']
        assert any("'"+tag+"':(" in line and d['sha256'] in line for line in config.splitlines()),tag
    sources=[('远漏细段实验_20261123/Train.tar','e1d19eb415bea20c9d812276499e1f2b'),
             ('.work/scale_bc_20261217/source/RefinedIDRiD_27.tar','47b3e3d51edee912cd05bd61f66307cf')]
    for p,h in sources: assert hash_file(ROOT/p,'md5')==h
    for i in (range(len(META)) if full else range(14,20)):
        r=META[i];p=drive(i)
        assert r['i']==i and p.stat().st_size==r['bytes'] and hash_file(p)==r['sha256'],p
    report=dict(commit=PR,reference_files=len(hits),weights=list(m),drive_files=len(META) if full else 6,
        idrid_sha256=[hash_file(ROOT/p) for p,h in sources],source_archives_md5_checked=2)
    if full:
        spec=json.loads((ARC.parent/'runner/assets.json').read_text('utf8'))
        assert len(spec['files'])==16
        for f in spec['files']:
            assert any((f['name'],f['sha256'],f['bytes'])==(r['file'],r['sha256'],r['bytes']) for r in META)
        for g in spec['join']:assert hash_file(ARC/g['path'])==g['sha256']
        report.update(colab_manifest_files=16,joined=len(spec['join']))
    return report,sources

def audit(full=False):
    if not __debug__:raise RuntimeError('Run without -O')
    report,sources=check_sources(full)
    print('Sources checked',report['reference_files'],'reference files,',report['drive_files'],'Drive files, 6 weights.',flush=True)
    roster=rows(DATA/'cohort.csv')
    cohort={r['uid']:r for r in roster}
    private=rows(CACHE/'key.csv')
    by={r['source_id']:r for r in private}
    assert len(roster)==len(cohort)==len(by)==len(private)==len({r['rgb_sha256'] for r in private})==219
    assert set(cohort)==set(r['uid'] for r in private)
    assert Counter(r['domain'] for r in roster)=={'IDRiD':81,'MAPLES':138}
    assert sum(int(r['n']) for r in roster)==4909
    assert Counter(r['domain'] for r in roster if int(r['n']))=={'IDRiD':74,'MAPLES':47}
    seen=set()
    def verify(key,ds,rgb,vessel,he,valid,fov=None):
        row=by[key];uid=row['uid'];h,w,c=rgb.shape
        assert c==3 and uid not in seen and row['historical']==str(int(ds=='MAPLES')),uid
        t=cohort[uid]
        assert ds==t['domain'] and h==int(t['H']) and w==int(t['W'])
        assert sha(rgb.tobytes())==row['rgb_sha256'] and sha(('scaleBC-v1/'+row['rgb_sha256']).encode())[:12]==uid,uid
        assert np.array_equal(np.load(CACHE/'rgb'/f'{uid}.npy',allow_pickle=False),rgb)
        with np.load(CACHE/'truth'/f'{uid}.npz',allow_pickle=False) as ref:
            area=np.unpackbits(ref['field'],axis=1,count=w).astype(bool)
            if fov is not None:
                assert np.array_equal(fov,area)
                vessel=vessel&area
            mask=np.stack([vessel,he,valid&area])
            assert flat(mask)==row['masks_sha256'],uid
            assert np.array_equal(np.packbits(mask,axis=-1),np.load(CACHE/'native_masks'/f'{uid}.npy',allow_pickle=False))
            assert np.isfinite(ref['aff']).all() and ref['aff'].shape==(2,3)
            assert abs(np.linalg.det(ref['aff'][:,:2])**.5-float(t['scale_px']))<=5.01e-6
            masks=np.unpackbits(ref['masks'],axis=-1,count=1021).astype(bool)
            assert masks.shape==(7,1021,1021)
            support,scored,vas,lesion,ring,thin,mid=masks
            assert not (scored&~support).any() and not (ring&(~scored|lesion)).any()
            assert not ((thin|mid)&~vas).any() and not (thin&mid).any()
            for k,a in [('ring',ring),('n',thin&ring),('mid',mid&ring),('far_n',thin&scored&~lesion&~ring)]:
                assert int(t[k])==int(a.sum()),(uid,k)
        seen.add(uid)
        if len(seen)%50==0:print('Paired RGB and mask verification',len(seen),flush=True)
    for (p,_),count in zip(sources,[54,27]):
        with tarfile.open(ROOT/p) as tf:
            names=tf.getnames()
            imgs={Path(n).stem:n for n in names if '/Images/' in n and n.lower().endswith(('.jpg','.png'))}
            labels={Path(n).stem.removesuffix('_vessel'):n for n in names if '/Labels/' in n and n.endswith('.png')}
            assert len(imgs)==count and set(imgs)==set(labels)
            for key,n in imgs.items():
                rgb=im(tf.extractfile(n).read(),'RGB');lab=im(tf.extractfile(labels[key]).read())
                verify(key,'IDRiD',rgb,lab==24,lab==127,lab>0)
    files=set()
    for i in range(14,20):
        with zipfile.ZipFile(drive(i)) as z:
            for m in z.infolist():
                x=Path(m.filename)
                assert x.parts[:2]==('datasets','maples') and x not in files and len(x.parts)==5
                assert z.read(m)==(ARC/x).read_bytes()
                files.add(x)
    assert len(files)==690 and {x for x in files if x.name=='image.tif'}=={x.relative_to(ARC) for x in (ARC/'datasets/maples').glob('*/*/image.tif')}
    for folder in sorted({(ARC/x).parent for x in files}):
        def get(n):return im((folder/n).read_bytes())>0
        verify(folder.name,'MAPLES',im((folder/'image.tif').read_bytes(),'RGB'),
               get('vessel.png'),get('lesion.png'),~get('uncertain.png'),get('fov.png'))
    assert seen==set(cohort)
    geo=rows(ARC/'angle_reference/geometry.csv')
    assert len(geo)==len({g['image'] for g in geo})==82
    errors=[]
    for g in geo:
        uid=by[g['image']]['uid'];t=cohort[uid]
        a,b,c,d,theta,coverage,p95=(float(g[k]) for k in ['axis1','axis2','cx','cy','rotation','scored_fraction','p95_residual'])
        q=np.deg2rad(theta)
        rot=np.array([[np.cos(q),-np.sin(q)],[np.sin(q),np.cos(q)]])
        expected=np.column_stack([rot@np.diag(np.array([a,b])/(1000 if t['domain']=='IDRiD' else 900))@rot.T,[c,d]])
        with np.load(CACHE/'truth'/f'{uid}.npz',allow_pickle=False) as ref:
            errors.append(float(np.max(np.abs(expected-ref['aff']))))
        assert abs(coverage-float(t['angular_coverage']))<=5.01e-6 and abs(p95-float(t['ellipse_p95']))<=5.01e-6
    assert max(errors)<1e-9
    report.update(scope='available219',paired=len(seen),idrid=[54,27],maples=[110,28],maples_files=len(files),
        eligible={'IDRiD':74,'MAPLES':47},thin_points=4909,prior_affines=len(errors),max_prior_affine_error=max(errors),
        cohort_sha256=hash_file(DATA/'cohort.csv'),key_sha256=hash_file(CACHE/'key.csv'))
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    report=audit(args.full)
    out=A/('audit_full.json' if args.full else 'audit_inputs.json')
    out.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('PASS verified',report['paired'],'images and native masks,',report['prior_affines'],'historical projections.',flush=True)
