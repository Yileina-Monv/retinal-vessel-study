"""Use a foreground Colab L4 cell. Write each completed photo to mounted Drive before starting the next."""
import os,sys,json,subprocess,hashlib,csv,zipfile,tempfile,traceback,platform,shutil,time
from pathlib import Path
from drive_checkpoint21 import Store,TAGS,STAGES,checked,write,digest,encode,now,validate
HERE=Path(__file__).resolve().parent
PR=HERE.parent
KIT='c24d0601573d9780ce4e3e010a68f8b4366743614d11aae7451013d7b42a998e'
def get_kit(inp,dest):
    manifest=json.loads((inp/'parts.json').read_text('utf8'))
    assert manifest['combined']==KIT
    h=hashlib.sha256()
    with dest.open('xb') as f:
        for i,(name,entry) in enumerate(sorted(manifest['parts'].items()),1):
            assert name=='PR26-219-private.zip.%03d'%i
            b=(inp/name).read_bytes()
            if len(b)!=entry[0] or digest(b)!=entry[1]:raise ValueError('bad source part '+str(i))
            f.write(b);h.update(b)
    if h.hexdigest()!=KIT:raise ValueError('wrong private kit')
def check_device(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0) not in ('L4','NVIDIA L4'):
        raise RuntimeError('需要单张 NVIDIA L4，当前没有匹配的运行时。未启动推理。')
def cmd(*args,cwd=HERE):
    subprocess.run([sys.executable,'-B','-X','utf8','-u',*args],check=True,cwd=cwd)
def prepare(inp):
    import pandas as pd
    dest=PR.parent/'source.zip'
    get_kit(inp,dest)
    with zipfile.ZipFile(dest) as z:
        assert len(z.infolist())==157
        for name in z.namelist():
            assert name.startswith('PR26/') and (PR.parent/name).resolve().is_relative_to(PR)
            assert not name.startswith('PR26/BC20/')
        z.extractall(PR.parent)
    cmd('rebuild.py',cwd=PR)
    for table,n in [('cohort',219),('sites_near',806)]:
        a,b=[pd.read_csv(PR/rel/'data'/(table+'.csv'),encoding='utf-8-sig') for rel in ['available219/replay','recorded219']]
        assert len(a)==len(b)==n
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-8,rtol=1e-10)
    (HERE/'continuation').mkdir(exist_ok=True)
    (HERE/'continuation'/'READY').write_text(now())
def archived_windows(inp):
    # Ordering and cross-device auditing only. Never read Windows scores into L4 checkpoints.
    p=inp/'BC20-local-0072.zip'
    if not p.is_file():return {}
    x=checked(p.read_bytes())
    assert len(x)==144
    order={}
    for k,b in x.items():
        if not k.endswith('.json'):continue
        uid=Path(k).stem
        assert k=='continuation/checkpoints/grid20/I27/'+uid+'.json'
        validate('grid20','I27',uid,b,x[k[:-5]+'.npz'])
        order[uid]=json.loads(b)
    assert len(order)==72
    return order
def early_reference(bench,tag):
    from kernel20 import encode,replace,weights20,altered
    def make(tg,row,ls,audit):
        def generator(m,t,check):
            for side,factor in [('h',1.5),('z',2/3)]:
                x=bench.up(t,bench.STEPS[side])
                a=encode(m,x)
                yield side+'_orig',replace(m,a,a['E3'])
                for op in ('change','sham'):
                    state=altered(m,a,x,weights20(m,factor,op),0,2)
                    yield side+'_'+op+'_early',replace(m,state,state['E3'])
        return bench.SIDE,generator
    try:bench.execute(tag,'early_ref21',make,6,store_points=True)
    finally:weights20.cache_clear()
def cross_hardware(windows,folder):
    diffs=[]
    for uid,ref in windows.items():
        old={k['arm']:k for k in ref['rows']}
        new=json.loads((folder/(uid+'.json')).read_text())['rows']
        for r in new:
            prev=old[r['arm']]
            assert prev['n']==r['n'] and prev['ring']==r['ring']
            diffs.append(abs(r['D1']-prev['D1']))
    return dict(photos=len(windows),conditions=len(diffs),different=sum(d>1.e-12 for d in diffs),max_d1_pp=max(diffs,default=0)*100)
def run_stage(store,stage,tag,windows):
    import bench,space20,grid20,route21,torch
    from photo20 import pack20
    stage_dir=bench.ARCH/stage/tag
    roster={r['uid'] for r in bench.ROSTER}
    assert len(roster)==121 and set(windows)<=roster
    completed=store.restore(stage,tag,stage_dir,roster)
    last=bench.cache_rows
    origin=bench.ROSTER
    if stage=='grid20' and tag=='I27':
        bench.ROSTER=sorted(origin,key=lambda r:r['uid'] in windows)
    info={'stage':stage,'weight':tag,'total':121}
    print(now(),stage,tag,'restored',len(completed),'/ 121',flush=True)
    store.status('running',**info,completed=len(completed))
    def commit(path,rec):
        uid=path.stem
        assert path.parent==stage_dir and uid in roster and uid not in completed
        last(path,rec)
        store.store(stage,tag,uid,path.read_bytes(),path.with_suffix('.npz').read_bytes())
        completed.add(uid)
        store.status('running',**info,completed=len(completed))
        if len(completed)%5==0 or len(completed)==1:print('Drive readback',stage,tag,len(completed),flush=True)
    bench.cache_rows=space20.cache_rows=commit
    try:
        if stage=='early_ref21':
            early_reference(bench,tag)
            pack20(list(stage_dir.glob('*.json'))+list(stage_dir.glob('*.npz')),bench.META,stage+'_'+tag)
        else:{'space20':space20,'grid20':grid20,'route21':route21}[stage].run(tag)
    finally:
        bench.cache_rows=space20.cache_rows=last;bench.ROSTER=origin
        torch.cuda.empty_cache()
    assert completed==roster
    paths=[HERE/('BC20_'+stage+'_'+tag+'.zip'),bench.RAW/(stage+'_'+tag+'.csv'),bench.RAW/(stage+'_quality_'+tag+'.csv')]
    group={p.relative_to(HERE).as_posix():p.read_bytes() for p in paths}
    if stage=='grid20' and tag=='I27' and windows:
        group['windows_l4_overlap.json']=encode(cross_hardware(windows,stage_dir))
    file=store.save_result(stage+'_'+tag,group)
    store.status('stage complete',**info,completed=121,archive=file)
def summaries(store,tags):
    # A separate process for each summary prevents cross-stage state from entering the estimates.
    cmd('space_summary.py',*tags)
    cmd('effect20.py','grid20',*tags)
    cmd('route_stats21.py',*tags)
    cmd('tables20.py','--stage','space20','grid20','route21')
    if len(tags)==5:
        cmd('validate20.py','space20','grid20','route21')
        cmd('check_route21.py')
    folder=HERE/'continuation'/'summary'
    files={p.relative_to(HERE).as_posix():p.read_bytes() for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json','.txt','.csv')}
    name=store.save_result('paired_'+str(len(tags)),files)
    store.status('complete' if len(tags)==5 else 'primary pair complete',weights=len(tags),archive=name)
    print('Verified Drive result',name,flush=True)
def main(inp,source):
    import torch,cv2,scipy,pandas,numpy,skimage,PIL
    if not __debug__:raise RuntimeError('Do not use Python -O')
    check_device(torch)
    def guard():
        if not (inp/'parts.json').is_file() or not Path('/content/drive/MyDrive').is_dir():raise OSError('Drive disconnected')
    config=dict(kit=KIT,code=source,python=platform.python_version(),gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
        versions={x.__name__:str(x.__version__) for x in [torch,cv2,scipy,pandas,numpy,skimage,PIL]})
    store=Store(inp/'L4-results',config,guard)
    try:
        store.status('preparing')
        prepare(inp)
        old=archived_windows(inp)
        print('Private inputs verified. Windows checks preserved separately:',len(old),flush=True)
        write(HERE/'continuation'/'machine.json',encode(config))
        for i,tag in enumerate(TAGS,1):
            for stage in STAGES:
                run_stage(store,stage,tag,old)
            if i in (2,5):summaries(store,list(TAGS[:i]))
    except BaseException as exc:
        try:
            p=store.root/'progress.json'
            prev=json.loads(p.read_text()) if p.is_file() else {}
            store.status('interrupted',reason=type(exc).__name__,**{k:prev[k] for k in ('stage','weight','completed','total') if k in prev})
        except Exception:pass
        raise
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
