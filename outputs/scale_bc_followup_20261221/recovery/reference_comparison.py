"""Only compare IDRiD, where both the original PR and the recovered pool have all 81 inputs."""
from pathlib import Path
import csv,math
HERE=Path(__file__).resolve().parents[1]
A=HERE/'available219'
def take(folder,kind):
    series='all' if kind=='panel' else 's1.5-s1'
    metrics={'D1':74,'D0':74,'far_recall':81,'dice':81}
    results={}
    with (folder/'results'/f'{kind}.csv').open(encoding='utf-8-sig') as handle:
        for r in csv.DictReader(handle):
            if r['domain']!='IDRiD' or r['series']!=series or r['metric'] not in metrics:continue
            k=r['tag'],r['metric']
            assert r['unit']=='pp' and int(r['images'])==metrics[r['metric']] and k not in results
            results[k]=r
    assert len(results)==(4 if kind=='panel' else 20)
    return results
def main():
    checks=[]
    for table in ['panel','whole']:
        before=take(HERE/'reference',table)
        after=take(A/'replay',table)
        assert before.keys()==after.keys()
        for (tag,metric),r in before.items():
            q=after[tag,metric]
            def value(row,x):return float(row[x])
            for row in (r,q):
                assert abs(value(row,'left')-value(row,'right')-value(row,'mean'))<2e-6
            diff=value(q,'mean')-value(r,'mean')
            checks.append(dict(dataset='IDRiD',metric=metric,model=tag,photos=int(q['images']),
                PR_1x_pct=r['right'],PR_1p5x_pct=r['left'],PR_delta_pp=r['mean'],
                local_1x_pct=round(value(q,'right'),6),local_1p5x_pct=round(value(q,'left'),6),
                local_delta_pp=round(value(q,'mean'),6),local_minus_PR_delta_pp=round(diff,6),
                same_sign=value(q,'mean')*value(r,'mean')>0))
    assert len(checks)==24
    out=A/'IDRiD_PR对照.csv'
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(checks[0]))
        w.writeheader();w.writerows(checks)
    print('IDRiD comparable entries',len(checks),'same direction',sum(r['same_sign'] for r in checks))
    print('Largest absolute difference in pp',max(abs(r['local_minus_PR_delta_pp']) for r in checks))
if __name__=='__main__':main()
