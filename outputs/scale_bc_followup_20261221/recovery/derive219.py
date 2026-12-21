"""Derive an isolated 81+138 lab from the pristine, pinned PR26 scripts. No group results are copied."""
from pathlib import Path
import difflib
from adapt import change
root=Path(__file__).resolve().parents[1]
orig=root/'reference'
trial=root/'available219'
lab=trial/'replay'
lab.mkdir(exist_ok=True,parents=True)
def publish(dst,s):
    if dst.exists():
        if dst.read_text(encoding='utf-8')!=s:
            raise FileExistsError('Local edits, not overwriting: '+str(dst))
    else:dst.write_text(s,encoding='utf-8',newline='\n')
def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
def prepare(s):
    s=replace(s,"ROOT=HERE.parent","ROOT=HERE.parent\nINPUT_ROOT=ROOT.parent")
    s=replace(s,"SRC=CACHE/'source'","SRC=INPUT_ROOT/'.work/scale_bc_20261217/source'")
    s=replace(s,"ASSET=ROOT/","ASSET=INPUT_ROOT/")
    s=replace(s,"ARC=ROOT/","ARC=INPUT_ROOT/")
    s=replace(s,"(ROOT/'远漏","(INPUT_ROOT/'远漏")
    a=s.index('    with zipfile.ZipFile(ASSET/')
    b=s.index('    return sorted(list(ids',a)
    s=s[:a]+'''    # The 138 paired historical photos have five independently archived files each.
    m={}
    for p in sorted((ARC/'datasets/maples').glob('*/*/image.tif')):
        key=p.parent.name
        assert key not in m
        m[key]=('MAPLES',key,p.parent,None,None)
    assert len(m)==138
'''+s[b:]
    a=s.index('        with zipfile.ZipFile(arc)')
    b=s.index('    assert v.shape',a)
    s=s[:a]+'''        # Use the archived combined uncertainty mask as-is, never manufacture missing labels.
        rgb=image((arc/'image.tif').read_bytes(),'RGB')
        def old_mask(k):return image((arc/k).read_bytes())>0
        v,h=old_mask('vessel.png'),old_mask('lesion.png')
        valid=~old_mask('uncertain.png')
'''+s[b:]
    s=replace(s,"    if ds=='MAPLES':v &= field","    if ds=='MAPLES':\n        assert np.array_equal(field,old_mask('fov.png')),key\n        v &= field")
    s=replace(s,"masks_sha256=digest(np.packbits(np.stack([v,h,valid])).tobytes()),crosscheck=int(bool(prev))","masks_sha256=digest(np.packbits(np.stack([v,h,valid])).tobytes()),historical=int(bool(prev))")
    s=replace(s,"sum(r['crosscheck'] for r in private)==138","sum(r['historical'] for r in private)==138")
    s=replace(s,"print('Verified all 279 RGB and labels, previous matches',sum(r['crosscheck'] for r in private))","print('219 available pairs. Historical MAPLES samples:',sum(r['historical'] for r in private))")
    return s.replace('==279','==219')
def common(s):
    s=replace(s,"ARC=ROOT/","ARC=ROOT.parent/")
    assert s.count("(CACHE/'source/")==2
    s=s.replace("(CACHE/'source/","(ROOT.parent/'.work/scale_bc_20261217/source/")
    s=replace(s,"    assert len(rows)==len({r['uid'] for r in rows})==279","    assert len(rows)==len({r['uid'] for r in rows})==219\n    assert sum(r['domain']=='IDRiD' for r in rows)==81 and sum(r['domain']=='MAPLES' for r in rows)==138")
    return s
def width(s):
    return replace(s,'assert len(a)==838 and','assert len(a)==len(pd.read_csv(DATA/"sites_near.csv")) and')
changes=[]
for f in sorted((orig/'replay').glob('*')):
    if f.suffix not in ('.py','.json'):continue
    if f.name=='fetch_replicas.py':continue
    t=f.read_text(encoding='utf-8')
    mod={'common.py':common,'prepare.py':prepare,'width.py':width}
    s=mod[f.name](t) if f.name in mod else t
    s=change(f.name,s)
    dst=lab/f.name
    if dst.exists() and s!=t and dst.read_text(encoding='utf-8')==t:
        dst.write_text(s,encoding='utf-8',newline='\n')
    publish(lab/f.name,s)
    if s!=t:changes.extend(difflib.unified_diff(t.splitlines(True),s.splitlines(True),'reference/replay/'+f.name,'available219/replay/'+f.name))
publish(trial/'protocol.md',(orig/'protocol.md').read_text(encoding='utf-8'))
(trial/'changes.diff').write_text(''.join(changes),encoding='utf-8',newline='\n')
print('Scope: 81 IDRiD, 138 MAPLES. Only this directory may hold subset results:',trial)
