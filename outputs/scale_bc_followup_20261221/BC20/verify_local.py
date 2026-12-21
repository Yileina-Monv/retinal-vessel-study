"""Recheck the local recovered PR26 kit without changing legacy files."""
from pathlib import Path
import sys,os,datetime,hashlib,zipfile,json,platform,subprocess,importlib.metadata
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
OUT=BASE/'continuation'
OUT.mkdir(exist_ok=True)
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def main():
    import torch
    gpu=torch.cuda.get_device_name(0)
    assert torch.cuda.is_available() and __debug__
    state=dict(device=gpu,torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),system=platform.system(),
        versions={v:importlib.metadata.version(v) for v in ['numpy','scipy','pandas','opencv-python-headless','scikit-image','pillow']},
        started=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=sha(BASE/'plan.md'))
    print(state,flush=True)
    assert gpu=='NVIDIA GeForce RTX 5080'
    assert sha(BASE/'received'/'BC20_points.zip')=='af5da5e929d3dad98125de668e7e9dfcc6759780d202af6e2b3c5019e895f843'
    with zipfile.ZipFile(BASE/'received'/'BC20_points.zip') as z:
        for ln in z.read('SHA256SUMS.txt').decode('utf8').splitlines():
            h,k=ln.split('  ',1)
            assert hashlib.sha256(z.read(k)).hexdigest()==h
        assert z.read('plan.md').decode().strip()==(BASE/'plan.md').read_text(encoding='utf8').strip()
        print('Colab BC20_points readback OK',flush=True)
    sys.path.insert(0,str(ROOT/'recovery'))
    from audit_inputs import audit
    report=audit()
    print('PASS local source, weights, raw images, labels, projection',report['paired'],report['thin_points'],flush=True)
    lab=ROOT/'available219'/'replay'
    state['replay']={f.name:sha(f) for f in lab.glob('*.py')}
    for k in ['cohort','sites_near']:
        v=lab/'data'/(k+'.csv')
        state[k]=sha(v)
    state['dataset']=report
    (OUT/'machine.json').write_text(json.dumps(state,indent=2),encoding='utf8')
    (OUT/'READY').write_text(state['started'])
    print('READY local',flush=True)
if __name__=='__main__':main()
