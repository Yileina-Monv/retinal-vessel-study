"""Create a local-only private evidence bundle, without photos, raw data inputs, weights or cloud credentials."""
from photo20 import *
import datetime,ast,csv
from validate20 import STAGES
ROOT=BASE/'continuation'
def main():
    audit=json.loads((ROOT/'summary'/'audit20.json').read_text())
    assert len(audit['results'])==len(STAGES)
    archives=[]
    for r in audit['results']:
        assert len(r['files'])==5
        for item in r['files']:
            f=BASE/item['archive']
            assert sha(f.read_bytes())==item['sha256']
            archives.append(f)
    assert len(set(archives))==35 and len(STAGES)==7
    # Source modules used for actual runs and verification only. No legacy transport wrappers.
    modules='domain21 check_route21 route21 route_stats21 test_route21 check_overlap21 overlap21 bundle_check21 resume21 restore20 bench support green19 photo20 point readbackpoints compare_point20 verify_local runner20 pilot20 precheck20 sanity20 space20 space_summary cross20 focused20 readout20 phase20 kernel20 grid20 content20 content_check contrasts20 effect20 tables20 validate20 package20'.split()
    code=[BASE/(s+'.py') for s in modules]
    for p in code:ast.parse(p.read_text(encoding='utf8'))
    docs=[BASE/(s+'.md') for s in ['plan','space_notes','pitch_notes','readout_notes','content_notes','overlap_notes','route_notes','domain_notes','复算说明','实验详表','机制小结']]
    files=code+docs+archives+[BASE/'BC20_overview.csv',BASE/'BC20_summary.csv',ROOT/'machine.json',ROOT/'READY',BASE/'received'/'BC20_points.zip']
    files+=list((BASE/'point20').glob('*'))
    files+=[f for f in (BASE/'received').glob('*.log') if 'package20.py' not in f.read_text(encoding='utf8',errors='replace') and 'bundle_check21.py' not in f.read_text(encoding='utf8',errors='replace')]
    files+=[p for p in (ROOT/'summary').rglob('*') if p.is_file() and p.suffix in ('.csv','.txt','.json')]
    files+=list((ROOT/'evidence').glob('*.csv'))
    files+=list(BASE.glob('*.txt'))
    for p in [BASE/'BC20_重点结果.csv',BASE/'mainrows20.py']:
        if p.is_file():files.append(p)
    entries=[]
    members={}
    for f in sorted(set(files)):
        assert f.exists() and f.is_file() and f.resolve().is_relative_to(BASE)
        assert f.suffix in ('.py','.md','.txt','.csv','.json','.log','.zip','')
        members[f.relative_to(BASE).as_posix()]=f
    for key in ['scales','residual','confirm19']:
        name=f'BC19_{key}.zip'
        p=BASE.parent/'BC19'/'received'/name
        if not p.is_file():p=BASE/name
        with zipfile.ZipFile(p) as old:check20(old)
        members[name]=p
    for name,f in sorted(members.items()):
        entries.append(dict(path=name,size=f.stat().st_size,sha256=sha(f.read_bytes())))
    target=BASE/'BC20_manifest.csv'
    save20(pd.DataFrame(entries),target)
    print('manifest',len(entries),sum(a['size'] for a in entries),flush=True)
    dest=BASE/'BC20_private.zip'
    tmp=BASE/'BC20_private.pending'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.write(target,target.name)
        for v in entries:
            p=members[v['path']]
            z.write(p,v['path'],compress_type=zipfile.ZIP_STORED if p.suffix=='.zip' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist())==len(entries)+1
        assert z.read(target.name)==target.read_bytes()
        for v in entries:
            assert sha(z.read(v['path']))==v['sha256']
    tmp.replace(dest)
    h=sha(dest.read_bytes())
    (BASE/'BC20_private.zip.sha256').write_text(h+'  '+dest.name+'\n',encoding='ascii')
    print('PASS PRIVATE READBACK',dest.name,dest.stat().st_size,h)
if __name__=='__main__':main()
