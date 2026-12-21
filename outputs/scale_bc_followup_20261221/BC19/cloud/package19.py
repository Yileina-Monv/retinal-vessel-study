"""Assemble the audit trail after all jobs have finished on the same L4 host."""
from safekeep import *
import shutil,subprocess,csv,io
PUBLIC=BASE/'share19'
TAB=LAB/'summary'
SOURCE=['support.py','bootstrap.py','prior.py','pipeline.py','bench.py','green19.py','h2lib.py','screen19.py','grid19.py',
        'summary19.py','run19.py','checkcv.py','precision19.py','exact19.py','audit19.py','atlas19.py','readout.py','recount19.py','replicate19.py','residual19.py','runresidual.py','positive19.py','runpositive.py','tables19.py','phase19.py','phase_smoke19.py','relate19.py','safekeep.py','package19.py']
BASIC=['scales','scales_agreement','green19','h2','h2_agreement','paths','channel','phase','positive','residual','replication']
def export(tables=BASIC,extra=()):
    PUBLIC.mkdir(exist_ok=True)
    code=PUBLIC/'cloud'
    code.mkdir(exist_ok=True)
    for name in list(SOURCE)+list(extra):
        path=BASE/name
        assert path.is_file()
        if name.endswith('.py'):compile(path.read_text(),str(path),'exec')
        shutil.copyfile(path,code/name)
    for name in ('verify_public.py','方案.md','上采样追试.md','通道复核约定.md','非负复查.md','响应分解追试.md','换权重复验.md','复跑记录.md'):
        shutil.copyfile(BASE/name,PUBLIC/name)
    assert digest(PUBLIC/'方案.md')==json.loads((LAB/'protocol.json').read_text())['sha256']
    for name in ('machine.json','protocol.json','phase_plan.json','link_plan.json','positive_plan.json','residual_plan.json','replication_plan.json'):shutil.copyfile(LAB/name,PUBLIC/name)
    for name,plan in [('phase_plan.json','上采样追试.md'),('link_plan.json','通道复核约定.md'),('positive_plan.json','非负复查.md'),('residual_plan.json','响应分解追试.md'),('replication_plan.json','换权重复验.md')]:
        assert digest(PUBLIC/plan)==json.loads((LAB/name).read_text())['sha256']
    for name in ('local_to_ring.csv','family.csv'):shutil.copyfile(TAB/name,PUBLIC/name)
    for tag in ('I27','M27'):shutil.copyfile(TAB/f'channels_{tag}.csv',PUBLIC/f'channels_{tag}.csv')
    audits={p.stem:json.loads(p.read_text()) for p in sorted(TAB.glob('*_audit.json'))}
    (PUBLIC/'checks.json').write_text(json.dumps(audits,indent=2,ensure_ascii=False))
    od=PUBLIC/'results.csv';rows=0;cols=None
    with od.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for key in tables:
            with (TAB/f'{key}.csv').open(encoding='utf-8-sig',newline='') as inp:
                it=csv.reader(inp)
                h=next(it)
                assert 'images' in h and not {'uid','point','site','x','y'}&set(h)
                if cols is None:
                    cols=h;w.writerow(['analysis',*cols])
                assert cols==h
                for r in it:
                    assert int(r[h.index('images')])>=10
                    w.writerow([key,*r]);rows+=1
    print('aggregate estimates',rows,flush=True)
    subprocess.run([sys.executable,'-B',str(PUBLIC/'verify_public.py')],check=True)
    return PUBLIC
def logs():
    logdir=LAB/'logs';logdir.mkdir(exist_ok=True)
    for p in BASE.glob('*.log'):
        if p.stem in ['testcv5']:continue
        log=p.read_text(errors='replace')
        assert not any(z in log.lower() for z in ['access_token','authorization:','/token','proxy-token','bearer '])
        (logdir/p.name).write_text(log)
    return list(logdir.glob('*.log'))
def evidence():
    pats=['*.csv','*.json']
    files=[p for name in ('evidence','summary','panels') for pat in pats for p in (LAB/name).glob(pat)]
    files.extend([LAB/'machine.json',LAB/'protocol.json'])
    make('evidence',files+logs())
def share():
    files=[p for p in PUBLIC.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt']
    for p in files:
        txt=p.read_text(encoding='utf-8-sig')
        assert not re.search(r'(?:access_token|proxy-token)\s*[:=]\s*[A-Za-z0-9._-]{8,}|C:\\Users\\|/content/(?:drive/MyDrive|private)\b',txt,flags=re.I),p.name
        if p.suffix=='.csv':
            fields=next(csv.reader(io.StringIO(txt)))
            assert not set(fields)&{'uid','site','path','patient','point','x','y'}
    (PUBLIC/'SHA256SUMS.txt').write_text(''.join(f'{digest(f)}  {f.relative_to(PUBLIC)}\n' for f in sorted(files)))
    result=make('share',files,anchor=PUBLIC)
    assert result['files']==len(files)
    return result
def transport():
    # Some notebook clients convert .py and .md. Plain text copies preserve the exact bytes.
    rows=[]
    for f in sorted(PUBLIC.rglob('*')):
        if not f.is_file():continue
        rel=f.relative_to(PUBLIC)
        assert len(rel.parts)<=2
        move='pub19_'+str(len(rows))+('.txt' if f.suffix in ('.py','.md','.tex') else f.suffix)
        shutil.copyfile(f,BASE/move)
        assert digest(f)==digest(BASE/move)
        rows.append(dict(relative=str(rel),transfer=move,bytes=f.stat().st_size,sha256=digest(f)))
    (BASE/'transfer19.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
    print(len(rows),'files prepared',flush=True)
if __name__=='__main__':
    export()
    evidence()