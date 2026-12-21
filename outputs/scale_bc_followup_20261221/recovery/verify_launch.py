"""Compatibility checks for the actual command-line runs, including no-target and whole-cohort cases."""
import json,csv,math,statistics
from pathlib import Path
from audit_results import rows, equal, ROOT, A, LAB
def main():
    cohorts=rows(LAB/'data/cohort.csv')
    ids=[r['uid'] for r in cohorts]
    assert len(ids)==len(set(ids))==219
    def run(name):
        p=ROOT/'experiments'/name
        info=json.loads((p/'run.json').read_text('utf8'))
        assert info['status']=='complete'
        a=rows(p/'per_image.csv');b=rows(p/'summary.csv')
        assert len(a)==info['rows']==len(set((r['tag'],r['uid'],r['scale']) for r in a))
        return info,a,b
    info,rec,summ=run('baseline_i27_219')
    assert info['uids']==ids and len(rec)==438 and info['args']['all']
    src=rows(LAB/'data/whole_I27.csv')
    base={(r['uid'],r['arm']):r for r in src if r['arm'] in ['s1','s1.5']}
    assert len(base)==438
    fields=0
    for r in rec:
        old=base[r['uid'],'s'+format(float(r['scale']),'g')]
        assert set(old)-{'arm'}==set(r)-{'scale'}
        for k in old:
            if k=='arm':continue
            assert equal(r[k],old[k]),(k,r[k],old[k])
            fields+=1
    tests=[]
    for item in summ:
        ds=item['domain'];s=float(item['scale']);k=item['metric']
        used=[r['uid'] for r in cohorts if r['domain']==ds]
        pairs=[(float(base[u,'s1'][k]),float(base[u,f's{s:g}'][k])) for u in used]
        pairs=[(a,b) for a,b in pairs if math.isfinite(a) and math.isfinite(b)]
        old=[a*100 for a,b in pairs];new=[b*100 for a,b in pairs];delta=[100*(b-a) for a,b in pairs]
        assert len(delta)==int(item['images'])
        for col,values in [('reference_pct',old),('value_pct',new),('delta_pp',delta)]:
            assert abs(float(item[col])-statistics.fmean(values))<1e-8
        assert int(item['improved'])==sum(v>1e-8 for v in delta)
        assert int(item['declined'])==sum(v< -1e-8 for v in delta)
        assert int(item['tied'])==sum(abs(v)<=1e-8 for v in delta)
        tests.append((ds,k,s))
    assert len(set(tests))==16
    _,none,summary=run('no_target')
    assert len(none)==12 and all(math.isnan(float(r['D1'])) and math.isnan(float(r['D0'])) for r in none)
    for r in summary:
        if r['metric'] in ['D0','D1']:assert r['images']=='0' and r['value_pct']==r['delta_pp']==''
    one,d,_=run('one_selected')
    assert {r['uid'] for r in d}==set(one['uids']) and len(one['uids'])==1 and [float(r['scale']) for r in d]==[1.,1.25,1.5]
    _,cpu,_=run('cpu_i27')
    assert len(cpu)==2 and all(math.isfinite(float(r['dice'])) for r in cpu)
    result=dict(scope='available219',tag='I27',run='baseline_i27_219',photos=len(ids),scales=[1,1.5],
                ordinary_rows=len(rec),checked_fields=fields,matched_summaries=len(tests),
                unscorable_rows_preserved=len(none),custom_scale_rows=len(d),cpu_rows=len(cpu),tolerance=1e-8)
    (A/'audit_all_cli.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('PASS',result)
if __name__=='__main__':main()
