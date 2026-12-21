"""Reuse only full, matching local fold-0 preprocessed caches. No pickle execution."""
from stage import LOCAL, ARC, HERE, sha, put
import numpy as np
import json
from pathlib import Path
def main():
    relative='outputs/nnunet_scale_20261121/preprocessed/Dataset871_RefinedVessel'
    src=LOCAL/relative
    dst=ARC/relative
    conf=['dataset.json','dataset_fingerprint.json','nnUNetPlans.json','ready.json']
    for f in conf:assert (src/f).read_bytes()==(dst/f).read_bytes(),f
    cases=json.loads((dst/'ready.json').read_bytes())
    assert cases==json.loads((ARC/'outputs/refined_idrid_20261121/split.json').read_bytes())
    assert len(set(cases['train']))==36 and len(set(cases['dev']))==18 and not set(cases['train'])&set(cases['dev'])
    c='native_numpy_2d'
    assert json.loads((src/'nnUNetPlans.json').read_bytes())['configurations']['2d']['data_identifier']==c
    files={}
    for case in cases['train']:
        with np.load(src/c/(case+'.npz'),allow_pickle=False) as a:
            for k,suffix in [('data','.npy'),('seg','_seg.npy')]:
                b=np.load(src/c/(case+suffix),allow_pickle=False)
                assert np.isfinite(b).all() and np.array_equal(b,a[k]),case
        for suffix in ['.npz','.npy','_seg.npy','.pkl']:
            f=case+suffix
            b=(src/c/f).read_bytes()
            put(dst/c/f,b)
            files[f]=sha(b)
    assert len(files)==144 and set(files)=={x.name for x in (dst/c).iterdir()}
    (HERE/'nn_cache_sources.json').write_text(json.dumps(files,indent=2),encoding='utf8')
    print('Matched 4 Colab metadata files. Verified 36 training samples (NPZ vs NPY) and copied 144 cache files.')
if __name__=='__main__':main()
