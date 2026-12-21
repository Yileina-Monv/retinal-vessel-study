"""A single anonymous row per photograph. All metrics are five-model in-image means."""
import csv,math,statistics
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'available219'
LAB=ROOT/'replay'
D=LAB/'data'
def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def data(name):return read(D/(name+'.csv'))
tags=['I27','M27','I28','I29','M28']
def main():
    cohort=data('cohort')
    assert len(cohort)==219 and len({r['uid'] for r in cohort})==219
    panel={(r['uid'],r['metric']):r for r in data('panel')}
    scores={(t,r['uid'],r['arm']):r for t in tags for r in data('whole_'+t) if r['arm'] in ['s1','s1.5']}
    assert len(scores)==2190
    pairs={r['uid']:int(r['paired']) for r in data('location_coverage')}
    sites=Counter(r['uid'] for r in data('sites_near'))
    report=[]
    for r in cohort:
        u=r['uid']
        line=dict(uid=u,数据集=r['domain'],原图高=r['H'],原图宽=r['W'],近区像素=r['ring'],近区细点=r['n'],
                  可匹配细点=pairs.get(u,0),定向位置=sites[u],远区细点=r['far_n'])
        for field,desc in [('D1','近区D1'),('D0','近区D0'),('far_recall','远区召回'),('dice','全图Dice')]:
            old,new=[[float(scores[t,u,arm][field]) for t in tags] for arm in ['s1','s1.5']]
            a,b=(100*statistics.fmean(x) for x in [old,new])
            if field in ['D1','D0']:
                if int(r['n']):
                    assert abs((b-a)-100*float(panel[u,field]['change']))<1e-8
                    assert all(abs(new[i]-old[i]-float(panel[u,field][t]))<1e-8 for i,t in enumerate(tags))
                else:assert math.isnan(a) and math.isnan(b)
            for suffix,x in zip(['_1倍_百分比','_1.5倍_百分比','_变化_百分点'],[a,b,b-a]):
                line[desc+suffix]=round(x,6) if math.isfinite(x) else None
        line['D1提升权重数']=panel[u,'D1']['up'] if int(r['n']) else None
        line['D1下降权重数']=panel[u,'D1']['down'] if int(r['n']) else None
        line['命令示例_从PR26目录运行']='.\\start.cmd --uids '+u+' --tags I27 M27 I28 I29 M28 --scales 1 1.5'
        report.append(line)
    assert sum(r['可匹配细点'] for r in report)==4724
    assert sum(r['定向位置'] for r in report)==806
    for r in read(LAB/'results/panel.csv'):
        mapping={'D1':'近区D1','D0':'近区D0','far_recall':'远区召回','dice':'全图Dice'}
        if r['metric'] not in mapping or r['series']!='all':continue
        k=mapping[r['metric']]+'_变化_百分点'
        vals=[x[k] for x in report if x['数据集']==r['domain'] and x[k] is not None]
        assert len(vals)==int(r['images']) and abs(statistics.fmean(vals)-float(r['mean']))<1e-6
    with (ROOT/'逐图索引.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]))
        w.writeheader();w.writerows(report)
    print('PASS catalog: 219 unique photographs, 121 with near D1. All paired means match panel.csv.')
if __name__=='__main__':main()
