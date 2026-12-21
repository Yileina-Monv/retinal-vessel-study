"""Run the 219-image offline recovery in a clean, extracted copy. No downloads or training.
Frozen checkpoints are external to Git. Local historical results are never overwritten.
"""
from pathlib import Path
import os,sys,hashlib,json,subprocess,argparse,datetime,platform,importlib.metadata
ROOT=Path(__file__).resolve().parent
DST=ROOT/'available219'
LAB=DST/'replay'
META=DST/'rebuild_state.json'
GROUPS={
'prepare':[
    'recovery/unpack_maples.py',
    'recovery/derive219.py',
    'reference/verify.py',
    'reference/replay/test_mechanism.py',
    'prepare.py',
    'real.py --select',
    'recovery/audit_inputs.py'],
'baseline':[
    'whole.py','precision.py','tails.py','fusion.py','profiles.py','spatial.py',
    'recovery/panel219.py','recovery/audit_results.py','recovery/reference_comparison.py'],
'probes':[
    'paired.py --modes layers','architecture.py','decode.py --tags I27 M27 F0 R1 R2 R3',
    'read_ring.py','case_link.py','interfaces.py','bands.py --e3','normalization.py'],
'local':[
    'real.py --kinds near --paths','real.py --kinds mid far','real.py --kinds near --tags I28 I29 M28',
    'context.py','contrast.py','signal_test.py','signal_test.py --focus','trace_green.py --e3','pooling.py',
    'location.py --mode prepare','location.py --mode boundary','location.py --mode run --brief',
    'location.py --mode run --taper','phantom.py','phantom.py --measured','width.py','gridded.py','location.py --mode summary'],
'all':['stats.py','mechanism_stats.py','pooling.py --summary','bands.py --summary','examples.py',
       'projection.py','figures.py','check.py','recovery/audit_results.py','recovery/catalog.py']}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def moment():return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat()
def verify_package():
    p=ROOT/'SHA256SUMS.txt'
    if not p.is_file():raise SystemExit('此处是已恢复的工作目录。请在离线包新解压的副本内运行 rebuild.cmd，原始结果保持不变。')
    paths=set()
    for line in p.read_text('utf8').splitlines():
        h,name=line.split('  ',1);f=ROOT/name
        if f.resolve().is_relative_to(ROOT) and f.is_file() and name not in paths and digest(f)==h:
            paths.add(name)
        else:raise SystemExit('离线包文件缺失或不一致 '+name)
    if len(paths)<100 or not {'rebuild.py','experiment.py','recovery/stage.py','recovery/derive219.py','reference/replay/common.py'}<=paths:
        raise SystemExit('离线包清单不完整。')
    print('已验证离线包内的文件',len(paths),flush=True)
    return digest(p)
def venv_info():
    names='torch numpy scipy pandas pillow opencv-python-headless scikit-image matplotlib'.split()
    versions={'python':platform.python_version()}
    for name in names:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='unavailable'
    import torch
    versions['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return versions
def save(state):
    out=META.with_suffix('.pending')
    out.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf8')
    out.replace(META)
def snapshot():
    files=[p for p in [*LAB.glob('*.py'),*LAB.glob('*.json'),DST/'protocol.md'] if p.is_file()]
    return {p.relative_to(DST).as_posix():digest(p) for p in files}
def launch(cmd,log):
    name,*args=cmd.split()
    f=(ROOT if '/' in name else LAB)/name
    print('运行',cmd,flush=True)
    with log.open('x',encoding='utf8') as out:
        with subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(f),*args],cwd=ROOT,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as proc:
            for line in proc.stdout:
                out.write(line);out.flush()
                print(line.rstrip(),flush=True)
            status=proc.wait()
    if status:raise SystemExit(f'已在 {cmd} 停止，日志位于 {log}。已完成步骤已记录。')
def main():
    p=argparse.ArgumentParser(description='只对离线包的新副本复算。默认仅解包、校验及准备 219 张图，后续计算可按阶段继续。')
    p.add_argument('--through',choices=GROUPS,default='prepare')
    p.add_argument('--plan',action='store_true',help='只打印运行顺序')
    p.add_argument('--verify-only',action='store_true',help='只读检查离线包的所有文件')
    args=p.parse_args()
    if not __debug__:raise SystemExit('请勿使用 Python -O 关闭断言。')
    steps=[]
    for group,commands in GROUPS.items():
        steps.extend((group,cmd) for cmd in commands)
        if group==args.through:break
    if args.plan:
        for i,(group,cmd) in enumerate(steps,1):print(i,group,cmd)
        return
    package=verify_package()
    if args.verify_only:return
    for key,val in [('OMP_NUM_THREADS','2'),('MKL_NUM_THREADS','2'),('OPENBLAS_NUM_THREADS','1'),('PYTHONIOENCODING','utf-8')]:
        os.environ[key]=val
    os.environ['MPLCONFIGDIR']=str(DST/'.work/scale_bc_20261217/plotcache')
    version=venv_info()
    if args.through!='prepare' and not version['gpu']:raise SystemExit('完整批量复算需要 CUDA。请先用默认 prepare，再用 start.cmd --device cpu 试跑。')
    cfg=dict(version=version,manifest=package)
    if META.is_file():
        state=json.loads(META.read_text(encoding='utf8'))
        if state['cfg']!=cfg or (state.get('source') and state['source']!=snapshot()):
            raise SystemExit('运行环境、输入清单或实验代码发生改变。请重新解压到空目录，避免误用已有缓存。')
        if state.get('source') and state.get('prepared'):
            from recovery.audit_inputs import audit
            if audit()['cohort_sha256']!=state['prepared']:raise SystemExit('数据校验未通过。')
    else:
        if DST.exists() and any(DST.iterdir()):
            raise SystemExit('发现非本脚本生成的实验目录，已停止。请使用空目录重新解压。')
        DST.mkdir(parents=True,exist_ok=True)
        state=dict(cfg=cfg,done=[],created=moment())
        save(state)
    logs=ROOT/'logs'
    logs.mkdir(exist_ok=True)
    for i,(group,cmd) in enumerate(steps,1):
        if i<=len(state['done']):
            if cmd!=state['done'][i-1]['cmd']:raise SystemExit('运行顺序已变化，已停止。')
            continue
        log=logs/(f'{i:02d}_{group}_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log')
        state.update(current=cmd);save(state)
        launch(cmd,log)
        if cmd=='recovery/derive219.py':state['source']=snapshot()
        if cmd=='recovery/audit_inputs.py':state['prepared']=digest(LAB/'data/cohort.csv')
        state['done'].append(dict(cmd=cmd,end=moment(),log=log.name))
        state.update(current=None);save(state)
    template=ROOT/'recovery/lab_template.ipynb'
    notebook=ROOT/'实验入口.ipynb'
    if template.is_file() and not notebook.exists():
        with notebook.open('xb') as f:f.write(template.read_bytes())
    print(f'已完成至 {args.through}。可在离线目录使用 start.cmd 或实验入口.ipynb 运行新实验。')
if __name__=='__main__':
    if sys.version_info < (3,11):raise SystemExit('离线恢复脚本需要 Python 3.11 及以上版本。')
    sys.path.insert(0,str(ROOT/'recovery'))
    main()
