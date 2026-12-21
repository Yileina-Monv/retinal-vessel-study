"""Build readable outputs and validate local links, row coverage and archive checksums on Colab."""
from package19 import *
import re,ast
from html.parser import HTMLParser
from urllib.parse import unquote
def run(*args):
    subprocess.run([sys.executable,'-B','-u',*args],cwd=BASE,check=True)
def validate():
    content=(PUBLIC/'README.md').read_text()
    assert not '@@' in content
    for p in sorted(PUBLIC.glob('*.md')):
        data=p.read_text(encoding='utf-8-sig')
        for url in re.findall(r'\]\(([^)]+)\)',data):
            if url.startswith(('https://','#')):continue
            relative=(PUBLIC/unquote(url.split('#')[0])).resolve()
            assert relative.is_relative_to(PUBLIC) and relative.exists(),(p.name,url)
    for p in PUBLIC.rglob('*.py'):ast.parse(p.read_text())
    for name in ['study.html','atlas.html','ordinary.html']:
        f=PUBLIC/name
        html=f.read_text()
        assert len(html)>10000 and not any(c in html.lower() for c in ('<script','<iframe','<object','<embed','fetch(','onload='))
    for p in [PUBLIC/'family.csv',PUBLIC/'local_to_ring.csv']:
        with p.open(encoding='utf-8-sig') as f:
            assert all(int(r['images'])>=10 for r in csv.DictReader(f))
    print('Links, source syntax and local offline content OK')
def build():
    export(extra=['article19.py','reader19.py','compile19.py','报告模板.md','尺度模板.md'])
    run('tables19.py')
    run('tables19.py','--check')
    run('article19.py')
    run('atlas19.py')
    run('reader19.py')
    validate()
    print('assembled',flush=True)
def seal():
    validate()
    run(str(PUBLIC/'verify_public.py'))
    run('tables19.py','--check')
    evidence()
    share()
    transport()
    for line in (PUBLIC/'SHA256SUMS.txt').read_text().splitlines():
        h,k=line.split('  ',1)
        assert digest(PUBLIC/k)==h
    for remote,local in [('study.html','BC19_study.html'),('README.md','BC19_report.txt'),('results.csv','BC19_aggregates.csv'),
              ('atlas.html','BC19_atlas.html'),('复跑记录.md','BC19_replay.txt')]:
        f=PUBLIC/remote
        shutil.copyfile(f,BASE/local)
        print(json.dumps(dict(file=local,bytes=f.stat().st_size,sha256=digest(f))),flush=True)
    print('SEALED',flush=True)
if __name__=='__main__':
    if '--seal' in sys.argv:seal()
    else:build()