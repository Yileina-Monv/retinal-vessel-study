"""Test the final bundle in an isolated working folder. CPU statistics only. No image or model loading."""
from pathlib import Path
import hashlib,subprocess,zipfile,tempfile,sys,os,json,csv,shutil
ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'BC20_private.zip'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert __debug__
    h=digest(ARCHIVE)
    assert h==(ROOT/'BC20_private.zip.sha256').read_text('ascii').split()[0]
    reports=['BC20_summary.csv','BC20_overview.csv','BC20_重点结果.csv']
    # Bind the audit to our known local source before executing the isolated copies.
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='bundle_test_') as name:
        new=Path(name).resolve()
        assert new.parent==ROOT and new.name.startswith('bundle_test_')
        with zipfile.ZipFile(ARCHIVE) as z:
            for entry in z.infolist():
                p=(new/entry.filename).resolve()
                assert p.is_relative_to(new) and p!=new and not p.exists()
                assert p.suffix.lower() in ('.csv','.json','.zip','.log','.py','.md','.txt','')
                if p.suffix=='.py':assert z.read(entry)==(ROOT/entry.filename).read_bytes()
            z.extractall(new)
        expected={fn:digest(new/fn) for fn in reports}
        assert all(digest(ROOT/k)==v for k,v in expected.items())
        print('archive',h,'self-contained result readback',flush=True)
        def run(*args):
            opt=[sys.executable,'-B','-X','utf8','-u',*args]
            r=subprocess.run(opt,cwd=new,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                 text=True,encoding='utf8',errors='replace',env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'})
            if r.returncode:
                print(r.stdout[-2200:],flush=True)
                raise RuntimeError(args)
            print(' '.join(args),r.stdout.rstrip().splitlines()[-1],flush=True)
        run('restore20.py','--write')
        run('restore20.py')
        # Start a second workspace from the physical scores and source only.
        # Do not provide precomputed summary CSVs, audit records or point estimates.
        extracted=new
        new=extracted/'clean_replay'
        assert not new.exists() and new.resolve().parent==extracted
        (new/'received').mkdir(parents=True)
        (new/'continuation').mkdir()
        for item in extracted.iterdir():
            if item.is_file() and item.suffix in ('.py','.md','.zip'):
                shutil.copy2(item,new/item.name)
        src=extracted/'received'/'BC20_points.zip'
        shutil.copy2(src,new/'received'/src.name)
        for k in ['checkpoints','evidence']:
            src=extracted/'continuation'/k
            assert src.resolve().parent==extracted/'continuation' and src.is_dir()
            shutil.copytree(src,new/'continuation'/k)
        assert not (new/'point20').exists() and not (new/'continuation'/'summary').exists()
        assert not list(new.glob('*.csv'))
        print('clean replay with no pre-existing summaries',flush=True)
        run('point.py')
        run('readbackpoints.py')
        run('compare_point20.py')
        run('space_summary.py')
        run('focused20.py')
        run('cross20.py')
        for stage in ('phase20','readout20','content20','kernel20','grid20'):
            run('effect20.py',stage)
        run('overlap21.py')
        run('test_route21.py')
        run('route_stats21.py')
        run('tables20.py')
        run('check_overlap21.py')
        run('check_route21.py')
        run('domain21.py')
        run('mainrows20.py')
        run('validate20.py')
        for fn,reference in expected.items():
            assert digest(new/fn)==reference,fn
            with (new/fn).open(encoding='utf-8-sig',newline='') as f:
                count=sum(1 for _ in csv.DictReader(f))
            print('byte-identical',fn,count,'rows',reference,flush=True)
        for name in ['domain21/domain_summary.csv','domain21/denominators.csv']:
            sub=Path('continuation/summary')/name
            assert digest(new/sub)==digest(ROOT/sub)
        ref=Path('continuation/summary/audit20.json')
        a,b=[json.loads((p/ref).read_text('utf8')) for p in [ROOT,new]]
        a.pop('utc');b.pop('utc')
        assert a==b
        for fn in ['audit_overlap21.json','audit_route_points21.json']:
            ref=ref.with_name(fn)
            assert json.loads((ROOT/ref).read_text())==json.loads((new/ref).read_text())
    print('PASS private archive, complete score reconstruction and camera-free statistical replay',flush=True)
if __name__=='__main__':main()
