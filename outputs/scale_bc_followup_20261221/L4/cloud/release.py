"""Collect only numerical summaries for the local checkout, retain raw evidence separately."""
from pathlib import Path
from xml.etree import ElementTree as ET
import sys,hashlib,json,shutil,zipfile
import pandas as pd
B=Path('/content')
O=B/'continuation'
S=O/'summary'
root=B/'share'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def public():
    from verify_public import audit
    from atlas import render
    render()
    root.mkdir(exist_ok=True)
    groups=[]
    selections={
       'recorded5':None,'green':['site_D1_delta','site_D0_delta','D1_delta','unchanged_cut_D1_delta','other_D1_delta'],
       'green_contexts':None,'bands':['D1_','D0_'],'joint_band':None,
       'lattice':['gap_z'],'recombine':['D1_n','D1_z','D1_delta','dice_n','dice_z','dice_delta'],
       'weights27':['D1_gain','D1_n','D1_z'],'weights27_scores':['D1_gain','D1_n','D1_z','dice_n','dice_z','dice_gain'],
       'pitch':['D1'],'pitch_context':None,'pitch_link':['matched','local','matched_fixed','all'],
       'gradient':['intact_near','erased_near','intact_gradient_','intact_fd_','erased_gradient_','intact_rms','intact_mean'],
       'step_path':None,'rms_replay':None,'operations':['site_D1_loss','site_D1_remain','site_D1_gain','site_D1_change_in_loss','D1_loss','local_loss','log_amplification_','E3_RMS_'],
       'sampling':['D1_all','D1_dense','D1_sparse','D1_min5'],'scale_link':None,
       'screen':None}
    fields='tag domain series metric unit images mean lo hi median pos tie neg'.split()
    for stem,keep in selections.items():
        f=pd.read_csv(S/f'{stem}.csv',float_precision='round_trip')
        if keep:f=f[f.series.str.startswith(tuple(keep))]
        f=f[f.images>=10]
        if stem=='pitch':f=f[f.series=='D1']
        if stem=='bands':f=f[f.series.isin(['D1_'+k for k in ['E0','E1','E2','E3','B','all','E13']])]
        assert len(f)>0,stem
        t=f[fields].copy()
        t.insert(0,'analysis',stem);groups.append(t)
    df=pd.concat(groups,ignore_index=True)
    assert not df.isna().any().any()
    df.to_csv(root/'results.csv',index=False,encoding='utf-8-sig')
    shutil.copyfile(B/'PR26_L4_results.html',root/'atlas.html')
    shutil.copyfile(B/'verify_public.py',root/'verify_public.py')
    result=audit(root)
    shutil.copyfile(root/'results.csv',B/'PR26_L4_aggregates.csv')
    print('aggregate hash',digest(root/'results.csv'),'chart hash',digest(root/'atlas.html'),flush=True)
    (S/'public_audit.json').write_text(json.dumps(result,indent=2))
    return result
def collect():
    from checkpoint import bundle
    first=bundle('summary')
    path=B/first['name']
    allowed=['remaining','continue_l4','initial_bootstrap','initial_stages','initial_firstwave','initial_repair','pitch_recheck','round3','recheck','repair','writeup','rms_validation']
    extra={str(f.relative_to(O)):f for f in [O/'initial_machine.json',O/'restoration.json',O/'restored_parts.json'] if f.is_file()}
    extra.update({'logs/'+s+'.log':B/(s+'.log') for s in allowed if (B/(s+'.log')).is_file()})
    extra.update({'share/'+p.name:p for p in root.iterdir() if p.is_file()})
    tmp=path.with_suffix('.tmp')
    with zipfile.ZipFile(path) as src,zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as dest:
        data={n:src.read(n) for n in src.namelist() if n!='SHA256SUMS.txt'}
        for name,p in extra.items():data[name]=p.read_bytes()
        checks=[]
        for k,b in sorted(data.items()):
            assert k.endswith(('.py','.csv','.log','.html','.ok','.json','.diff','.md','.txt')),k
            if k!='cloud/release.py':assert not any(s in b.lower() for s in [b'access_token=',b'refresh_token=',b'bearer ',b'oauth2.googleapis.com',b'colab-runtime-proxy-token=',b'c:\\users\\administrator']),k
            dest.writestr(k,b)
            checks.append(hashlib.sha256(b).hexdigest()+'  '+k+'\n')
        dest.writestr('SHA256SUMS.txt',''.join(checks))
    with zipfile.ZipFile(tmp) as z:
        assert not z.testzip()
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for h,n in (v.strip().split('  ',1) for v in checks))
    tmp.replace(path)
    files=[path,B/'PR26_L4_results.html',B/'PR26_L4_aggregates.csv']
    r=[dict(name=f.name,bytes=f.stat().st_size,sha256=digest(f),md5=hashlib.md5(f.read_bytes()).hexdigest()) for f in files]
    (B/'checkpoints.json').write_text(json.dumps(r,indent=2))
    print('Final verified archives',r,flush=True)
if __name__=='__main__':
    public()
    if '--public-only' not in sys.argv:collect()