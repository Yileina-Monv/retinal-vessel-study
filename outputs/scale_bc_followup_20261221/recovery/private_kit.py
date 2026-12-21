"""Create a private, local-only recovery ZIP. No historical cloud notebooks or credentials."""
import json,zipfile,hashlib,sys,argparse,os,tempfile,subprocess,csv
from pathlib import Path,PurePosixPath
from stage import ROOT, HERE, ARC, META, drive
from audit_inputs import hash_file
A=ROOT/'available219'
FINAL=ROOT/'PR26-219-private.zip'
def inventory(recorded):
    names={}
    def add(p,name=None,content=None):
        n=name or p.relative_to(ROOT).as_posix()
        if not n or n in names or ':' in n or '..' in n or n.startswith('/') or '\\' in n:raise ValueError(n)
        if content is not None:names[n]=content
        else:
            assert p.is_file() and p.resolve().is_relative_to(ROOT),p
            names[n]=p
    for base in ['.gitignore','环境版本.txt','start.cmd','experiment.py','rebuild.py','rebuild.cmd']:
        add(ROOT/base)
    guide=(ROOT/'离线包使用.md').read_text('utf8')
    if recorded:guide+='\n## 在本机已复算的结果\n\n本包另附 [recorded219](recorded219/) 快照。data 存放逐图和逐点记录，results 存放汇总和核验，figures 存放本地复算图。无需等全量重建即可查阅。新产生的输出写入 available219，任何重建步骤都不会读取 recorded219 的历史分数。原始影像、原文件名和逐图数据仅供本人授权环境内使用。\n'
    add(None,'README.md',guide.encode('utf8'))
    # Distribute only the new, clean entry notebook. Never include archived signed URLs or execution paths.
    notebook=json.loads((ROOT/'实验入口.ipynb').read_text('utf8'))
    for c in notebook['cells']:
        c['metadata']={}
        if c['cell_type']=='code':
            c['outputs']=[];c['execution_count']=None
    notebook['metadata']={'kernelspec':dict(name='python3',display_name='Python 3',language='python')}
    nb=json.dumps(notebook,indent=1,ensure_ascii=False)
    assert not any(t in nb.lower() for t in ['x-amz-signature','access_token','administrator','file:///','oauth2'])
    add(None,'recovery/lab_template.ipynb',nb.encode('utf8'))
    for p in ['stage.py','derive219.py','adapt.py','unpack_maples.py','audit_inputs.py','panel219.py','audit_results.py','catalog.py','verified_weights.json','pr26_public.zip']:
        add(HERE/p)
    meta=[None]*20
    for i in range(14,20):
        d=META[i];src=drive(i)
        assert hash_file(src)==d['sha256']
        meta[i]={k:d[k] for k in ['i','file','bytes','sha256','folder']}
        add(src)
    add(None,'recovery/drive_sources.json',json.dumps(meta,indent=2).encode('utf8'))
    with zipfile.ZipFile(HERE/'pr26_public.zip') as z:
        for f in z.namelist():
            if f.endswith('/'):continue
            n=f.removeprefix('outputs/scale_bc_20261217/')
            p=ROOT/'reference'/n
            assert n!=f and z.read(f)==p.read_bytes()
            add(p)
    for d in json.loads((HERE/'verified_weights.json').read_text('utf8')).values():
        src=ROOT/d['path'];assert hash_file(src)==d['sha256']
        add(src)
        for p in src.parent.glob('*.json'):
            if p.name in ['model.json','source_cuts.json']:add(p)
        if (src.parent/'ATTRIBUTION.txt').is_file():add(src.parent/'ATTRIBUTION.txt')
    for p in (ARC/'angle_reference/geometry.csv',ARC.parent/'runner/maples_split.json',
              ROOT/'远漏细段实验_20261123/Train.tar',ROOT/'.work/scale_bc_20261217/source/RefinedIDRiD_27.tar'):
        add(p)
    splits=json.loads((HERE/'verified_partitions.json').read_text('utf8'))
    for rel,fold in zip(['','fold_1','fold_2'],splits['idrid']):
        file=ROOT/'.work/training_check/outputs/refined_idrid_20261121'/rel/'split.json'
        assert hash_file(file)==fold['sha256']
        add(file)
    add(HERE/'verified_partitions.json')
    add(HERE/'reference_comparison.py')
    if recorded:
        audit=json.loads((A/'audit_all_cli.json').read_text('utf8'))
        assert audit['photos']==219 and audit['ordinary_rows']==438 and audit['matched_summaries']==16
        for kind,selected in [('data','cohort.csv panel.csv whole_I27.csv whole_M27.csv whole_I28.csv whole_I29.csv whole_M28.csv points_I27.csv points_M27.csv location_coverage.csv sites_near.csv'),
                           ('results','panel.csv whole.csv'),('figures','whole.png')]:
            for name in selected.split():add(A/'replay'/kind/name,'recorded219/'+kind+'/'+name)
        for p in [A/'audit_entry.json',A/'audit_all_cli.json',A/'逐图索引.csv',A/'IDRiD_PR对照.csv']:
            add(p,'recorded219/'+p.name)
        add(A/'audit_all_cli.json','recorded219/results/cli_check.json')
    assert len(names)==len({n.casefold() for n in names})
    return names
def build(dst,recorded):
    if dst.exists() or not dst.resolve().is_relative_to(ROOT):raise FileExistsError(dst)
    files=inventory(recorded)
    def manifest():
        return ''.join((hash_file(p) if isinstance(p,Path) else hashlib.sha256(p).hexdigest())+'  '+n+'\n' for n,p in sorted(files.items()))
    checksum=manifest()
    with zipfile.ZipFile(dst,'x',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n,p in sorted(files.items()):
            mode=zipfile.ZIP_STORED if n.endswith(('.zip','.png')) else zipfile.ZIP_DEFLATED
            if isinstance(p,Path):z.write(p,'PR26/'+n,compress_type=mode)
            else:z.writestr('PR26/'+n,p,compress_type=mode)
        z.writestr('PR26/SHA256SUMS.txt',checksum.encode('utf8'))
    check(dst)
    with (dst.parent/(dst.name+'.sha256')).open('x',encoding='utf8') as f:f.write(hash_file(dst)+'  '+dst.name+'\n')
    print('ZIP created and validated',dst.name,dst.stat().st_size,'bytes',flush=True)
def check(dst):
    with zipfile.ZipFile(dst) as z:
        meta=z.read('PR26/SHA256SUMS.txt').decode('utf8').splitlines()
        hsh={n:h for h,n in (q.split('  ',1) for q in meta)}
        assert len(hsh)==len(meta)>100 and len(hsh)+1==len(z.infolist())
        assert set(z.namelist())=={'PR26/SHA256SUMS.txt'}|{'PR26/'+n for n in hsh}
        for n,expected in hsh.items():
            assert not (':' in n or '..' in n or '\\' in n or n.startswith('/') or (n.endswith('.ipynb') and n!='recovery/lab_template.ipynb'))
            with z.open('PR26/'+n) as handle:
                assert hashlib.file_digest(handle,'sha256').hexdigest()==expected,n
        print('Read and hashed',len(meta),'entries',flush=True)
    return len(meta)
def try_extract(dst,full_test=True):
    count=check(dst)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='kit_test_') as td:
        work=Path(td).resolve()
        assert work.parent==ROOT.resolve() and work.name.startswith('kit_test_')
        with zipfile.ZipFile(dst) as z:
            for m in z.infolist():
                assert (work/m.filename).resolve().is_relative_to(work)
            z.extractall(work)
        test=work/'PR26'
        env=dict(os.environ)
        for name in ['PYTHONPATH','PYTHONHOME','MPLCONFIGDIR','VIRTUAL_ENV']:
            env.pop(name,None)
        env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env['PATH']
        env['PYTHONIOENCODING']='utf-8'
        def run(which,args):
            print('Test',which,args,flush=True)
            subprocess.run([str(test/which),*args],cwd=work,env=env,check=True)
        run('rebuild.cmd',['--verify-only'])
        evidence=dict(package=dst.name,files=count,sha256=hash_file(dst),standalone_directory=True)
        if full_test:
            run('rebuild.cmd',[])
            run('rebuild.cmd',[])
            assert (test/'实验入口.ipynb').read_bytes()==(test/'recovery/lab_template.ipynb').read_bytes()
            for a,b in [('replay/data/cohort.csv','cohort.csv'),('.work/scale_bc_20261217/key.csv','key.csv'),
                        ('replay/data/sites_near.csv','sites_near.csv'),('replay/data/sites_mid.csv','sites_mid.csv'),('replay/data/sites_far.csv','sites_far.csv')]:
                assert hash_file(test/'available219'/a)==hash_file(A/a),b
            run('start.cmd',['--device','cpu','--domains','IDRiD','--tags','I27','--name','standalone','--batch','2'])
            assert (test/'experiments/standalone/per_image.csv').read_bytes()==(ROOT/'experiments/cpu_i27/per_image.csv').read_bytes()
            assert (test/'experiments/standalone/summary.csv').read_bytes()==(ROOT/'experiments/cpu_i27/summary.csv').read_bytes()
            evidence.update(offline_inputs_match=True,prepare_reentry_passed=True,cpu_result_identical=True)
            if dst==FINAL:
                run('start.cmd',[])
                defaults=list((test/'experiments').glob('run_*'))
                assert len(defaults)==1
                def tab(f):
                    with f.open(encoding='utf-8-sig',newline='') as infile:return list(csv.DictReader(infile))
                sample=tab(defaults[0]/'per_image.csv')
                assert len(sample)==4 and sample==[r for r in tab(ROOT/'experiments/gpu_6/per_image.csv') if r['tag']=='I27']
                evidence.update(default_command_matched=4)
                libs=ROOT/'.tools/notebook'
                env.update(PYTHONPATH=str(libs),JUPYTER_PATH=str(libs/'share/jupyter'),IPYTHONDIR=str(work/'ipy'),
                           JUPYTER_CONFIG_DIR=str(work/'config'),MPLCONFIGDIR=str(work/'mpl'),
                           JUPYTER_RUNTIME_DIR=str(work/'run'),PYTHONDONTWRITEBYTECODE='1')
                subprocess.run([sys.executable,'-u','-B','-X','utf8',str(HERE/'standalone_notebook.py')],cwd=test,env=env,check=True)
                evidence.update(notebook_clean_template=True,notebook_code_cells_passed=8,notebook_recorded_baseline=True,
                                notebook_gpu_demo_exact=True)
        out=A/('offline_verified.json' if dst==FINAL else 'offline_pretest.json')
        out.write_text(json.dumps(evidence,indent=2),encoding='utf8')
        assert work.resolve().parent==ROOT.resolve() and work.name.startswith('kit_test_')
        print('PASS offline package',flush=True)
def main():
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('--pretest',action='store_true')
    p.add_argument('--verify-existing',action='store_true')
    p.add_argument('--pack-only',action='store_true')
    args=p.parse_args()
    if args.pretest:
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='stage_test_') as td:
            base=Path(td).resolve()
            assert base.parent==ROOT.resolve() and base.name.startswith('stage_test_')
            dst=base/'pretest.zip'
            build(dst,False)
            try_extract(dst)
            assert base.parent==ROOT.resolve() and base.name.startswith('stage_test_')
    else:
        if not args.verify_existing:build(FINAL,True)
        if not args.pack_only:try_extract(FINAL,full_test=False)
if __name__=='__main__':main()
