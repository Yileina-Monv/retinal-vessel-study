"""Read-only continuity check for already-completed offline inputs and L4 evidence after interruption."""
import os,sys,json,hashlib,zipfile,platform,datetime,importlib.metadata
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
OUT=BASE/'continuation'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    meta=json.loads((OUT/'machine.json').read_text())
    assert meta['protocol']==sha(BASE/'plan.md')
    assert platform.python_version()==meta['python']
    assert all(importlib.metadata.version(k)==v for k,v in meta['versions'].items())
    assert importlib.metadata.version('torch')==meta['torch']
    lab=ROOT/'available219'/'replay'
    assert {p.name:sha(p) for p in lab.glob('*.py')}==meta['replay']
    for name in ['cohort','sites_near']:assert sha(lab/'data'/(name+'.csv'))==meta[name]
    for phase in ['space20','phase20','readout20']:
        summary=json.loads((OUT/'summary'/('audit20_'+phase+'.json')).read_text())
        for item in summary['results'][0]['files']:
            assert sha(BASE/item['archive'])==item['sha256']
    print('validated existing code, software versions, roster, sites, 15 checkpoint archives')
    sys.path.insert(0,str(ROOT/'recovery'))
    from audit_inputs import audit
    data=audit()
    assert data==meta['dataset'],[k for k,v in data.items() if meta['dataset'].get(k)!=v]
    print('verified all inputs and masks from baseline',data['paired'],data['thin_points'])
    from compare_point20 import check
    check()
    print('PASS continuity',datetime.datetime.now(datetime.timezone.utc).isoformat())
if __name__=='__main__':main()
