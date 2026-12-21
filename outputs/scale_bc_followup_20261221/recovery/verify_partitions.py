"""Verify historical splits against the archived 54-image and 138-image sources.
No private identifier list is written to the pooled research tables.
"""
from pathlib import Path
import hashlib,json,tarfile,csv
from stage import ROOT,ARC,PRIOR,HERE
def main():
    def load(p):return json.loads(p.read_text(encoding='utf8'))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    train=ROOT/'远漏细段实验_20261123/Train.tar'
    def ids(p):
        with tarfile.open(p) as z:return {Path(n).stem for n in z.getnames() if '/Images/' in n and n.lower().endswith(('.png','.jpg'))}
    originals=ids(train)
    later=ids(ROOT/'.work/scale_bc_20261217/source/RefinedIDRiD_27.tar')
    assert len(originals)==54 and len(later)==27 and not (originals&later)
    order=sorted(originals,key=lambda k:hashlib.sha256(('refined-holdout-v1/'+k).encode()).hexdigest())
    seen=set();report=[]
    base=ROOT/'.work/training_check/outputs/refined_idrid_20261121'
    for index,rel in enumerate(['','fold_1','fold_2']):
        file=base/rel/'split.json'
        original=PRIOR/rel/'split.json'
        assert file.read_bytes()==original.read_bytes()
        if not index:assert file.read_bytes()==(ARC/'outputs/refined_idrid_20261121/split.json').read_bytes()
        version=load(file)
        train,dev=set(version['train']),set(version['dev'])
        assert len(train)==36 and len(dev)==18 and not train&dev and train|dev==originals
        assert not seen&dev and dev==set(order[index*18:index*18+18])
        seen.update(dev)
        report.append(dict(fold=index,train=36,dev=18,sha256=sha(file),matches_local=True))
    assert seen==originals
    split=ARC.parent/'runner/maples_split.json'
    m=load(split);groups={}
    for key,count in [('train',110),('dev',28)]:
        members={d.name for d in (ARC/'datasets/maples'/key).iterdir() if d.is_dir()}
        assert members==set(m[key]) and len(members)==len(m[key])==count
        groups[key]=members
    assert not groups['train']&groups['dev']
    from collections import Counter
    with (ROOT/'available219/.work/scale_bc_20261217/key.csv').open(encoding='utf-8-sig') as f:
        private=list(csv.DictReader(f))
    assert len(private)==219 and {r['source_id'] for r in private}==originals|later|groups['dev']|groups['train']
    plan=dict(scope='Historical splits only. Not scoring partitions in PR26.',idrid=report,
              idrid_prior_train_archive=54,prior_dev_union=len(seen),old_test_excluded_from_legacy_folds=27,
              maples=dict(train=110,dev=28,sha256=sha(split)),union_covers_current_219=True)
    (HERE/'verified_partitions.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    print('PASS IDRiD folds 3 x 36/18 match existing files, dev union = 54, prior test excluded. MAPLES 110/28.')
if __name__=='__main__':main()
