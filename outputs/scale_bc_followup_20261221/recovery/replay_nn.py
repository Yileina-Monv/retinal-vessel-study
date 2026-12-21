"""Check the staged Colab fold against both the original binary masks and the later fixed-algorithm replay."""
import json,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
from stage import ARC, LOCAL, ROOT, HERE, put, sha
import numpy as np,torch
sys.path.insert(0,str(ARC.parent/'runner'))
import scale_eval as ev
def main():
    torch.set_num_threads(2)
    family=Path('outputs/nnunet_scale_20261121')
    parent=family/'eval_paired/fold0/2027/standard'
    for f in ['dev.json','calibration.json']:
        assert (LOCAL/parent/f).read_bytes()==(ARC/parent/f).read_bytes()
    split=json.loads((ARC/'outputs/refined_idrid_20261121/split.json').read_bytes())
    original={r['image']:r for r in json.loads((ARC/parent/'dev.json').read_bytes()) if r['view']=='native' and r['point']=='fixed'}
    history=family/'inference_replay/f0_2027_standard.json'
    put(ARC/history,(LOCAL/history).read_bytes())
    recorded={r['image']:r for r in json.loads((ARC/history).read_bytes()) if r['view']=='native' and r['point']=='fixed'}
    assert set(original)==set(recorded)==set(split['dev']) and len(original)==18
    for case in split['dev']:
        rel=parent/(case+'.npz')
        put(ARC/rel,(LOCAL/rel).read_bytes())
    p,score,_=ev.setup(ARC)
    data,tr,dev=p.dataset(0)
    assert dev==split['dev'] and tr==split['train']
    wt=ARC/family/'models_paired/fold0/2027/standard/weights.pt'
    assert sha(wt.read_bytes())=='5a9e50bdf1e8beca133c2a787c662fedc1721022e4b1a4d7c2b5aab558727c58'
    m=ev.Model('nnunet',SimpleNamespace(device='cuda',nnunet_weight=wt),p)
    checks=[]
    for case in dev:
        d=data[case];x=m.probabilities(d['rgb'],scales=(1.,))[0][1.]
        with np.load(ARC/parent/(case+'.npz')) as z:old=np.unpackbits(z['native_fixed']).reshape(x.shape).astype(bool)
        diff=((x>=.5)&d['f'])!=old
        raw=original[case]
        values=score(d,x,.5)
        restored=score(d,old.astype('f'),.5)
        assert all(restored[k]==raw[k] for k in restored)
        delta={k:None if v is None else 100*(v-raw[k]) for k,v in values.items()}
        rec=recorded[case]
        err=max((abs(dif-rec[k]) if dif is not None and rec[k] is not None else (0 if dif==rec[k] else float('inf'))) for k,dif in delta.items())
        margin=float(np.max(np.abs(x[diff]-.5),initial=0))
        ok=(err<1e-8 and abs(margin-rec['max_margin'])<1e-7 and diff.sum()==rec['changed'] and d['f'].sum()==rec['fov'])
        checks.append(dict(case=case,pixel_flips=int(diff.sum()),old_replay_flips=rec['changed'],fov=int(d['f'].sum()),max_margin=margin,delta_pp=delta,record_discrepancy_pp=err,matches_fixed_replay=bool(ok)))
    report=dict(test='historical nnUNet native 0.5, fold0 seed2027',original_archive_metrics_verified=len(checks),matches=sum(r['matches_fixed_replay'] for r in checks),images=len(dev),total_original_flips=sum(r['pixel_flips'] for r in checks),max_error_pp=max(r['record_discrepancy_pp'] for r in checks),max_single_flips=max(r['pixel_flips'] for r in checks))
    print(report,flush=True)
    (HERE/'nnunet_recheck.json').write_text(json.dumps(dict(**report,per_image=checks),indent=2,allow_nan=False),encoding='utf8')
    assert report['matches']==18
if __name__=='__main__': main()
