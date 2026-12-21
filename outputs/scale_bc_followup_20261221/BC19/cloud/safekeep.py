"""Small private result snapshots and reproducibility packages, never the patient images."""
from pathlib import Path
from hashlib import sha256
import json,datetime,sys,zipfile,re,os
BASE=Path('/content')
LAB=BASE/'continuation'
def when():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def make(name,paths,anchor=LAB):
    assert re.fullmatch('[a-zA-Z0-9_-]+',name)
    paths=sorted(set(paths))
    assert len(paths)>0
    archive=BASE/('BC19_'+name+'.zip')
    tmp=archive.with_suffix('.writing')
    manifest={}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in paths:
            assert p.is_relative_to(anchor) and p.is_file() and p.suffix in ['.txt','.csv','.json','.md','.py','.npz','.log','.html','.svg','.tex']
            f=str(p.relative_to(anchor));buf=p.read_bytes()
            z.writestr(f,buf)
            manifest[f]=sha256(buf).hexdigest()
        z.writestr('SHA256SUMS.txt',''.join(f'{h}  {f}\n' for f,h in manifest.items()))
    with zipfile.ZipFile(tmp) as z:
        assert len(z.namelist())==len(paths)+1
        for f,h in manifest.items():assert sha256(z.read(f)).hexdigest()==h
    tmp.replace(archive)
    record=dict(file=archive.name,bytes=archive.stat().st_size,sha256=digest(archive),files=len(paths),utc=when())
    print(json.dumps(record),flush=True)
    return record
def checkpoint(stage,name=None):
    # Per-photo NPZ is committed before the JSON completion marker.
    files=[]
    for f in sorted((LAB/'checkpoints'/stage).glob('*/*.json')):
        files.append(f)
        if stage!='screen19':
            assert f.with_suffix('.npz').is_file()
            files.append(f.with_suffix('.npz'))
    if stage in ('h2','screen19'):files+=list((LAB/'panels').glob('*.json'))+list((LAB/'summary').glob('panel_*_audit.json'))
    return make(name or stage,files)
def gather(stages):
    for name in stages:checkpoint(name)
def checkrestore(f,expected):
    assert digest(f)==expected
    with zipfile.ZipFile(f) as z:
        for row in z.read('SHA256SUMS.txt').decode().splitlines():
            h,n=row.split('  ',1)
            p=LAB/n
            assert p.resolve().is_relative_to(LAB) and not p.is_symlink()
            assert p.suffix in ('.npz','.json','.csv') and n.split('/')[0] in ('panels','checkpoints','summary','evidence')
            buf=z.read(n)
            assert sha256(buf).hexdigest()==h
            if p.exists():assert digest(p)==h
            else:
                p.parent.mkdir(exist_ok=True,parents=True)
                p.write_bytes(buf)
    print('restored',f.name,flush=True)
if __name__=='__main__':gather(sys.argv[1:])