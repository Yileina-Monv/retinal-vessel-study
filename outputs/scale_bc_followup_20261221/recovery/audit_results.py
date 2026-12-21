"""Independent coverage, panel and quick-entry checks for the 219-image recovery."""
import csv,json,math,statistics,hashlib,argparse
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'available219'
CACHE=A/'.work/scale_bc_20261217'
LAB=A/'replay'
TAGS=['I27','M27','I28','I29','M28']
def rows(p):
    with p.open('r',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def equal(a,b):
    if a==b:return True
    x,y=float(a),float(b)
    return (math.isnan(x) and math.isnan(y)) or abs(x-y)<1e-8
def verify(quick=None):
    if not __debug__:raise RuntimeError('Run without -O')
    ref=rows(ROOT/'reference/results/panel.csv')
    panel=rows(LAB/'results/panel.csv')
    meta={r['uid']:r for r in rows(LAB/'data/cohort.csv')}
    ids={u for u,r in meta.items() if int(r['n'])}
    assert len(meta)==219 and len(ids)==121
    tab={}
    for tag in TAGS:
        records=rows(LAB/'data'/f'whole_{tag}.csv')
        arms=['s1','s1.5']+(['post','direct'] if tag in TAGS[:2] else [])
        for r in records:
            t,u,s=r['tag'],r['uid'],r['arm']
            assert t==tag and meta[u]['domain']==r['domain'] and int(meta[u]['n'])==int(r['n'])
            assert int(r['used_fp'])*1000<=15*int(r['ring'])
            assert (t,u,s) not in tab and s in arms
            assert math.isfinite(float(r['D1']))==(u in ids)
            tab[t,u,s]=r
        assert len(records)==len(meta)*len(arms)
        assert len(list((CACHE/'whole'/tag).glob('*.json')))==219
        for u in meta:
            stored=json.loads((CACHE/'whole'/tag/(u+'.json')).read_text('utf8'))
            assert len(stored)==len(arms) and {r['arm'] for r in stored}==set(arms)
            for r in stored:
                assert set(r)==set(tab[tag,u,r['arm']])
                assert all(equal(x,tab[tag,u,r['arm']][k]) for k,x in r.items())
    counted=0
    for tag in TAGS[:2]:
        p=CACHE/'float32'/tag
        assert {q.stem for q in p.glob('*.npz')}==ids
        for u in meta:
            with np.load(CACHE/'whole'/tag/(u+'.npz'),allow_pickle=False) as half:
                for arm in ['s1','s1.5']:
                    v=half[arm]
                    assert v.shape==(1021,1021) and v.dtype==np.float16
                    assert float(v.min())>=0 and float(v.max())<=1
                if u not in ids:continue
                with np.load(p/(u+'.npz'),allow_pickle=False) as full:
                    for arm in ['s1','s1.5']:
                        val=full[arm]
                        assert val.dtype==np.float32 and val.shape==(1021,1021)
                        assert float(val.min())>=0 and float(val.max())<=1
                        assert np.array_equal(val.astype('f2'),half[arm]),(tag,u,arm)
                        counted+=1
        print('Probabilities and scores checked',tag,flush=True)
    assert len(tab)==3066 and counted==484
    report=dict(scope='available219',full_PR_pool=False,whole_rows=len(tab),models=TAGS,
                standard_scale_scores=219*5*2,extra_controls=219*2*2,fp32_maps=counted,fp16_maps=219*2*2,D1={})
    for domain in ('IDRiD','MAPLES'):
        eligible=sorted(u for u in ids if meta[u]['domain']==domain)
        def means(s):
            return [100*statistics.fmean(float(tab[t,u,s]['D1']) for t in TAGS) for u in eligible]
        native,zoom=map(means,('s1','s1.5'))
        paired=[z-x for z,x in zip(zoom,native)]
        def overall(data):
            return next(r for r in data if (r['domain'],r['metric'],r['series'],r['tag'])==(domain,'D1','all','avg'))
        g=overall(panel)
        assert len(paired)==int(g['images'])
        for k,x in zip(['right','left','mean'],[native,zoom,paired]):
            assert abs(float(g[k])-statistics.fmean(x))<1e-8
        d=dict(eligible_images=len(paired),native_pct=statistics.fmean(native),zoom_pct=statistics.fmean(zoom),
            delta_pp=statistics.fmean(paired),lo_pp=float(g['lo']),hi_pp=float(g['hi']),
            improved=sum(x>1e-8 for x in paired),tied=sum(abs(x)<=1e-8 for x in paired),declined=sum(x< -1e-8 for x in paired))
        if domain=='IDRiD':
            base=overall(ref)
            assert d['eligible_images']==int(base['images'])
            d.update(public_pr_delta_pp=float(base['mean']),difference_pp=d['delta_pp']-float(base['mean']))
        else:
            d.update(missing_photos=60,comparison='not a like-for-like comparison to the original 198 photos')
        report['D1'][domain]=d
    if quick:
        p=ROOT/'experiments'/quick
        admin=json.loads((p/'run.json').read_text(encoding='utf8'))
        assert admin['status']=='complete' and admin['args']['device']=='cuda'
        exp=rows(p/'per_image.csv')
        assert len(exp)==len({(r['tag'],r['uid'],r['scale']) for r in exp})==24
        assert set(r['tag'] for r in exp)==set(TAGS+['F0']) and len({r['uid'] for r in exp})==2
        nr=nm=0
        for r in exp:
            tag,u,s=r['tag'],r['uid'],float(r['scale'])
            arm=f's{s:g}'
            v=np.load(p/'maps'/f'{tag}_{u}_{[1,1.5].index(s)}.npy',allow_pickle=False)
            assert v.dtype==np.float32 and v.min()>=0 and v.max()<=1
            if tag=='F0':continue
            q=tab[tag,u,arm]
            assert all(equal(r[k],q[k]) for k in q if k!='arm')
            nr+=1
            if tag not in TAGS[:2]:continue
            with np.load(CACHE/'float32'/tag/(u+'.npz'),allow_pickle=False) as full:
                assert np.array_equal(full[arm],v)
            nm+=1
        assert nr==20 and nm==8
        report.update(quick_trial_scores=len(exp),quick_vs_whole_scores_checked=nr,quick_vs_full_exact_maps=nm)
    return report
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--quick',help='optional local six-weight test folder name')
    a=ap.parse_args()
    report=verify(a.quick)
    (A/('audit_entry.json' if a.quick else 'audit_results.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print('PASS',report['whole_rows'],'rows,',report['fp32_maps'],'full precision maps.',flush=True)
