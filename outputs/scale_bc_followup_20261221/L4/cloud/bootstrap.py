"""Run on a verified L4 only. Follow an in-flight CLI copy, check and stage the recovered inputs."""
import os,sys,shutil,re,hashlib,zipfile,json,subprocess,datetime,time,platform,csv
from pathlib import Path
base=Path('/content')
root=base/'PR26'
lab=root/'available219/replay'
out=base/'continuation'
out.mkdir(exist_ok=True)
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run(*cmd):
    print(stamp(),'RUN',*cmd,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8','-u',*map(str,cmd)],cwd=root,check=True)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def setup():
    import torch,cv2,scipy,numpy,pandas,skimage,PIL
    gpu=torch.cuda.get_device_name(0)
    assert gpu in ('NVIDIA L4','L4') and torch.cuda.device_count()==1 and __debug__
    conf=dict(gpu=gpu,utc_start=stamp(),python=platform.python_version(),cuda=torch.version.cuda,versions={a.__name__:a.__version__ for a in [torch,cv2,scipy,numpy,pandas,skimage,PIL]},
              allocation=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip(),
              pr26='eb5d91efeb36bed8b55372d8a0d4ddf570fd04b1',source_sha256='c24d0601573d9780ce4e3e010a68f8b4366743614d11aae7451013d7b42a998e')
    print(conf,flush=True)
    (out/'machine.json').write_text(json.dumps(conf,indent=2))
    target=base/'PR26-219-private.zip'
    if not target.is_file():
        start=time.monotonic()
        tmp=target.with_suffix('.stage')
        with tmp.open('wb') as dest:
            for i in range(56):
                p=base/f'pr26part_{i:03d}'
                needed=min(12*1024**2,695316330-i*12*1024**2)
                while not p.exists() or p.stat().st_size!=needed:
                    if time.monotonic()-start>3600:raise TimeoutError(i)
                    time.sleep(3)
                with p.open('rb') as s:shutil.copyfileobj(s,dest)
                if i%5==4 or i==55:print(stamp(),'received',i+1,'of 56',flush=True)
        assert tmp.stat().st_size==695316330 and digest(tmp)==conf['source_sha256']
        tmp.rename(target)
    assert digest(target)==conf['source_sha256']
    if not (root/'SHA256SUMS.txt').exists():
        with zipfile.ZipFile(target) as z:
            assert len(z.namelist())==157 and all((base/n).resolve().is_relative_to(root) for n in z.namelist())
            z.extractall(base)
    run('rebuild.py')
    import pandas as pd,numpy as np
    def read(p):return pd.read_csv(p,encoding='utf-8-sig')
    for name,expected in [('cohort',219),('sites_near',806)]:
        a=read(lab/'data'/f'{name}.csv');b=read(root/'recorded219/data'/f'{name}.csv')
        assert len(a)==len(b)==expected
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-8,rtol=1e-10)
        print('cross-platform match',name,len(a),a.uid.nunique(),flush=True)
    assert a.uid.nunique()==115
    (out/'READY').write_text(stamp())
    print(stamp(),'READY',flush=True)
if __name__=='__main__':setup()