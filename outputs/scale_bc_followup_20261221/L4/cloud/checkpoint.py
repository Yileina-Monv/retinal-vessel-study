"""Small private checkpoint. Store completion evidence, code and numerical records only."""
from pathlib import Path
import zipfile,sys,hashlib,json,datetime
BASE=Path('/content')
OUT=BASE/'continuation'
LAB=BASE/'PR26/available219/replay'
groups={'green':['signal_paths'],'pr':['lattice_extra','bands'],'gradient':['derivative'],'weights':['recombine','weights27'],
        'pitch':['pitch_steps','matched'],'ops':['ops_'],'sampling':['sampler','width','screen_','photo_features','sampling_images']}
def checkfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bundle(key):
    assert key in groups or key=='summary'
    files={}
    if key=='summary':
        for p in (OUT/'summary').glob('*'):
            if p.suffix in ('.csv','.json','.png','.md','.txt','.svg'):files['summary/'+p.name]=p
        for p in OUT.glob('*.ok'):files['done/'+p.name]=p
        for p in BASE.glob('*.py'):
            if p.name not in ('sitecustomize.py','usercustomize.py'):files['cloud/'+p.name]=p
        for p in BASE.glob('*.log'):
            if p.stem in ['bootstrap','firstwave','stages','extra','follow','repair','recheck','round3','writeup','more']:
                files['logs/'+p.name]=p
        for p in [BASE/'PR26/available219/audit_inputs.json',BASE/'PR26/available219/changes.diff',OUT/'machine.json']:
            files[p.name]=p
    else:
        prefixes=tuple(groups[key])
        if key=='green':prefixes+=('green_',)
        if key=='pr':prefixes+=('bands_images',)
        if key=='pitch':prefixes+=('pitch_images',)
        for d in (LAB/'data',OUT/'evidence'):
            for p in d.glob('*.csv'):
                if p.name.startswith(prefixes):
                    assert p.name not in files,p
                    files[p.name]=p
        if key=='green':
            for n in ['sites_near','cohort']:files[n+'.csv']=LAB/'data'/(n+'.csv')
        if key=='pr' and (LAB/'results/bands.csv').exists():files['PR26_bands_derived.csv']=LAB/'results/bands.csv'
    assert files
    dest=BASE/('PR26_L4_'+key+'.zip')
    info={}
    tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for name,p in sorted(files.items()):
            b=p.read_bytes();info[name]=hashlib.sha256(b).hexdigest()
            z.writestr(name,b)
        z.writestr('SHA256SUMS.txt',''.join(h+'  '+n+'\n' for n,h in info.items()))
    with zipfile.ZipFile(tmp) as z:
        assert len(info)+1==len(z.namelist()) and z.testzip() is None
        for n,h in info.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
    tmp.replace(dest)
    item=dict(name=dest.name,bytes=dest.stat().st_size,sha256=checkfile(dest),md5=hashlib.md5(dest.read_bytes()).hexdigest(),files=len(info))
    print(item,flush=True)
    return item
if __name__=='__main__':
    r=[bundle(k) for k in sys.argv[1:]]
    (BASE/'checkpoints.json').write_text(json.dumps(r,indent=2))
