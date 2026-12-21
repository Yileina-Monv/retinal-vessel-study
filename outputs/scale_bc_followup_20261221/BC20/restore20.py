"""Materialize the individual score files from the private bundle. Existing files must already match."""
import argparse,hashlib,json,zipfile,sys,re,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SCORES=ROOT/'continuation'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_manifest():
    with (ROOT/'BC20_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        files=list(csv.DictReader(f))
    assert len(files)==len({d['path'] for d in files})
    for entry in files:
        p=ROOT/entry['path']
        if not p.resolve().is_relative_to(ROOT):raise ValueError(entry['path'])
        if not p.exists() and entry['path'] in ['BC19_residual.zip','BC19_confirm19.zip','BC19_scales.zip']:
            parent=(ROOT.parent/'BC19'/'received').resolve()
            p=parent/entry['path']
            if p.resolve().parent!=parent:raise ValueError(entry['path'])
        if not p.is_file():raise ValueError(entry['path'])
        if p.stat().st_size!=int(entry['size']) or sha(p)!=entry['sha256']:raise ValueError('mismatched file '+entry['path'])
    print('Verified bundle manifest',len(files))
def hydrate(stage,tag,count,archive,digest,write):
    assert stage in ('space20','phase20','content20','kernel20','grid20','readout20','route21')
    assert tag in ('I27','M27','I28','I29','M28')
    assert archive==f'BC20_{stage}_{tag}.zip'
    f=ROOT/archive
    if sha(f)!=digest:raise ValueError('archive mismatch '+archive)
    base=SCORES/'checkpoints'/stage/tag
    assert base.resolve().is_relative_to(ROOT)
    if write:base.mkdir(exist_ok=True,parents=True)
    changed=0;checked=0
    with zipfile.ZipFile(f) as z:
        checks={line[66:]:line[:64] for line in z.read('SHA256SUMS.txt').decode().splitlines()}
        assert len(checks)==count*2 and len(z.namelist())==len(checks)+1
        assert set(z.namelist())==set(checks)|{'SHA256SUMS.txt'}
        for name,expected in checks.items():
            if not re.fullmatch(rf'checkpoints/{stage}/{tag}/[0-9a-f]{{12}}\.(npz|json)',name):raise ValueError('bad archive member')
            target=SCORES/name
            assert target.resolve().parent==base.resolve() and not target.is_symlink()
            b=z.read(name)
            if hashlib.sha256(b).hexdigest()!=expected:raise ValueError('corrupt member')
            if target.is_file():
                if sha(target)!=expected:raise ValueError('different existing file '+name)
            elif write:
                with target.open('xb') as out:out.write(b)
                assert sha(target)==expected
                changed+=1
            checked+=1
    return checked,changed
def main():
    if not __debug__:raise ValueError('Do not run with -O')
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true',help='create missing JSON/NPZ files, never replace an existing file')
    p.add_argument('--stage',nargs='+',help='limit the check to completed stages in the current workspace')
    opt=p.parse_args()
    if opt.stage:
        sources=[SCORES/'summary'/('audit20_'+s+'.json') for s in opt.stage if s in ['space20','phase20','content20','kernel20','grid20','readout20','route21']]
        if not sources or len(sources)!=len(opt.stage):raise ValueError('Unknown stage')
    else:
        verify_manifest()
        sources=[SCORES/'summary'/'audit20.json']
    total=made=0
    for audit in sources:
        results=json.loads(audit.read_text(encoding='utf8'))['results']
        for row in results:
            assert len(row['files'])==5
            for rec in row['files']:
                n,w=hydrate(row['stage'],rec['tag'],rec['images'],rec['archive'],rec['sha256'],opt.write)
                total+=n;made+=w
            print(row['stage'],'OK',flush=True)
    print('PASS',total,'checked',made,'created')
if __name__=='__main__':main()
