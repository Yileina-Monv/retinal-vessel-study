"""Create one local evidence inventory or verify it, without touching the subject files.
New experiment folders, logs, the visual preview environment and user notebook edits are excluded.
"""
from pathlib import Path
from collections import Counter
import sys,json,datetime,hashlib
ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/'恢复校验清单.json'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()
def tracked():
    roots=['drive','available219','reference','replay','recovery','远漏细段实验_20261123','.work','retinal-vessel-study']
    for name in roots:
        for p in sorted((ROOT/name).rglob('*')):
            if not p.is_file():continue
            if any(t in p.parts for t in ['__pycache__','plotcache']):continue
            if 'pending' in p.suffixes or '.pending' in p.suffixes:raise OSError('Incomplete file '+str(p))
            yield p
    for name in ['.gitignore','experiment.py','rebuild.py','start.cmd','rebuild.cmd','verify.cmd','protocol.md',
                 'followup.md','interventions.md','环境版本.txt','PR26-219-private.zip','PR26-219-private.zip.sha256']:
        yield ROOT/name
def make():
    if INDEX.exists():raise FileExistsError('An existing inventory will not be replaced.')
    if not (ROOT/'available219/audit_all_cli.json').is_file():raise FileNotFoundError('Full-cohort baseline audit is missing')
    files={}
    for path in tracked():
        n=path.relative_to(ROOT).as_posix()
        assert n not in files and path.resolve().is_relative_to(ROOT)
        files[n]=[path.stat().st_size,digest(path)]
    total=sum(r[0] for r in files.values())
    report=dict(when=datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),algorithm='SHA-256',
        scope='available219 and restored archives; excludes new experiments, logs, editable notebook and test tooling',
        bytes=total,count=len(files),categories=dict(Counter(p.split('/')[0] for p in files)),files=files)
    tmp=INDEX.with_suffix('.pending')
    with tmp.open('x',encoding='utf8') as f:json.dump(report,f,indent=1,ensure_ascii=False)
    tmp.rename(INDEX)
    print('Wrote',len(files),'file hashes,',total,'bytes.')
def check():
    report=json.loads(INDEX.read_text(encoding='utf8'))
    if report['algorithm']!='SHA-256' or report['count']!=len(report['files']):raise ValueError('校验清单不完整')
    problems=[]
    for name,(size,expected) in report['files'].items():
        p=ROOT/name
        if not p.resolve().is_relative_to(ROOT):raise ValueError('校验清单中存在越界路径')
        if not p.is_file():problems.append(['缺少',name])
        elif p.stat().st_size!=size or digest(p)!=expected:problems.append(['内容已变化',name])
    if problems:
        for status,n in problems[:25]:print(status,n)
        raise SystemExit('未通过的文件数量 '+str(len(problems)))
    print(f"已核对 {report['count']:,} 个文件的 SHA-256，未发现缺失或改变。新实验、日志及可编辑笔记本不计入。")
if __name__=='__main__':
    if len(sys.argv)==1:check()
    elif sys.argv[1:]==['--create-once']:make()
    else:raise SystemExit('Use verify.cmd to perform a read-only integrity check.')
