"""Build PR26's private inputs from the local experiment folders and verified Colab exports.
Does not launch any recovered code. Existing nonidentical files cause an error.
"""
import hashlib, json, zipfile, io, sys, re, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'recovery'
LOCAL=ROOT.parent
PRIOR=LOCAL/'outputs/refined_idrid_20261121'
OLD=LOCAL/'outputs/day1_multiscale_20261128'
ARC=ROOT/'.work/colab_stagecheck/work'
CACHE=ROOT/'.work/scale_bc_20261217'
META=json.loads((HERE/'drive_sources.json').read_text(encoding='utf8'))
def drive(i):
    r=META[i]
    return ROOT/'drive'/r['folder']/r['file']
def sha(b): return hashlib.sha256(b).hexdigest()
def put(p,b,h=None):
    if not p.resolve().is_relative_to(ROOT.resolve()):raise RuntimeError(p)
    if h is not None and sha(b)!=h:raise RuntimeError('SHA mismatch '+str(p))
    if p.exists():
        if p.read_bytes()!=b:raise RuntimeError('different existing file '+str(p))
        return
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f: f.write(b)
def read(i):
    b=drive(i).read_bytes();r=META[i]
    assert sha(b)==r['sha256'] and len(b)==r['bytes'],r['file']
    return b
def add_from_pc():
    for i in [5,18,19]:
        if not drive(i).is_file():put(drive(i),(OLD/drive(i).name).read_bytes(),META[i]['sha256'])
    for k,p in [(21,LOCAL/'runs/prefetch_round1/m0_seed2026_dev10k_w1/last.pt'),(8,LOCAL/'outputs/nnunet_scale_20261121/models/fold0/2027/standard/weights.pt')]:
        if drive(k).exists() and drive(k-1).exists():continue
        with p.open('rb') as f:
            for i in [k,k-1]:put(drive(i),f.read(META[i]['bytes']),META[i]['sha256'])
            assert not f.read(1)
def stage_weights():
    train=ROOT/'远漏细段实验_20261123/Train.tar'
    if not train.exists():put(train,(PRIOR/'Train.tar').read_bytes())
    for p,h in [(train,'e1d19eb415bea20c9d812276499e1f2b'),(CACHE/'source/RefinedIDRiD_27.tar','47b3e3d51edee912cd05bd61f66307cf')]:
        assert hashlib.md5(p.read_bytes()).hexdigest()==h,p
    cfg=(ROOT/'reference/replay/common.py').read_text(encoding='utf8')
    weights={tag:(base,sub,h) for tag,base,sub,h in re.findall(r"'(\w+)':\((ARC|CACHE)/'([^']+)','([0-9a-f]{64})'\)",cfg)}
    assert set(weights)=={'F0','I27','I28','I29','M27','M28'}
    out={}
    for tag,(base,sub,h) in weights.items():
        dst=({'ARC':ARC,'CACHE':CACHE})[base]/sub
        if tag=='F0':
            b=read(21)+read(20);source='drive:21+20 (matched local M0)'
        elif tag.startswith('M') or (tag=='I27' and drive(1).exists()):
            i={'I27':1,'M27':3,'M28':2}[tag]
            with zipfile.ZipFile(io.BytesIO(read(i))) as z:
                b=z.read('state_dict.pt')
                for f in ['model.json','source_cuts.json','ATTRIBUTION.txt']:
                    if f in z.namelist():put(dst.parent/f,z.read(f))
            source='drive:'+str(i)
        else:
            fold=int(tag[1:])-27
            p=(PRIOR/('fold_'+str(fold)) if fold else PRIOR)/'rgb_only'/('base_20'+tag[1:])/'weights.pt'
            b=(p if p.is_file() else dst).read_bytes()
            source=str(p.relative_to(LOCAL))
        put(dst,b,h)
        out[tag]={'source':source,'path':dst.relative_to(ROOT).as_posix(),'sha256':h,'bytes':len(b)}
        print('MATCH',tag,h[:16])
    (HERE/'verified_weights.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
def stage_data():
    imgs={}
    for i in [17,16,15,14,19,18]:
        with zipfile.ZipFile(io.BytesIO(read(i))) as z:
            for m in z.infolist():
                name=m.filename
                match=re.fullmatch(r'datasets/maples/(train|dev)/([a-zA-Z0-9_-]+)/(image\.tif|vessel\.png|lesion\.png|uncertain\.png|fov\.png)',name)
                if not match or not 0<m.file_size<25000000:raise ValueError(name)
                part,key,kind=match.groups()
                if key not in imgs:imgs[key]=[part,set()]
                assert part==imgs[key][0] and kind not in imgs[key][1]
                imgs[key][1].add(kind)
                put(ARC/name,z.read(m))
    assert len(imgs)==138 and all(len(s)==5 for _,s in imgs.values())
    assert sum(x=='train' for x,s in imgs.values())==110
    print('Verified MAPLES historical examples: 110 train, 28 dev, 690 assets')
def audit():
    log=[]
    for i,r in enumerate(META):
        b=read(i)
        fname=r['file']
        if fname.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                assert z.testzip() is None
        if fname.endswith('.ipynb'):assert 'cells' in json.loads(b)
        log.append({'index':i,'name':fname,'bytes':len(b),'sha256':sha(b),'source':'PC verified against Drive' if i in [5,7,8,18,19,20,21] else 'Google Drive'})
    (HERE/'verified_drive.json').write_text(json.dumps(log,indent=2),encoding='utf8')
    print('Drive snapshot',len(log),'verified files,',sum(r['bytes'] for r in log),'bytes')
    nn=read(8)+read(7)
    manifest=json.loads(read(4))
    assert sha(nn) in json.dumps(manifest)
    put(ARC/'nnunet-idrid/weights.pt',nn)
    print('Original nnUNet weights reassembled:',len(nn),sha(nn))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',choices=['weights','data','audit'])
    opt=parser.parse_args()
    add_from_pc()
    if opt.only in [None,'weights']:stage_weights()
    if opt.only in [None,'data']:stage_data()
    if opt.only in [None,'audit']:audit()
