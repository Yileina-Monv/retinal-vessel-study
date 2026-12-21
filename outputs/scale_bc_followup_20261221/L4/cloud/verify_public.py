"""Offline cross-check of published group relations. Uses only standard Python and the adjacent CSV."""
from pathlib import Path
import csv,math,sys
from xml.etree import ElementTree as ET
def audit(root):
    rows=list(csv.DictReader((root/'results.csv').open(encoding='utf-8-sig')))
    assert rows and set(rows[0])==set('analysis tag domain series metric unit images mean lo hi median pos tie neg'.split())
    d={(r['analysis'],r['tag'],r['domain'],r['series'],r['metric']):r for r in rows}
    assert len(d)==len(rows)
    for x in rows:
        n=int(x['images'])
        assert 10<=n<=(138 if x['analysis']=='recorded5' and x['domain']=='MAPLES' else 81) and n==sum(int(x[k]) for k in ('pos','tie','neg'))
        assert all(math.isfinite(float(x[k])) for k in ('mean','lo','hi','median'))
        assert float(x['hi'])>=float(x['lo']) and x['domain'] in ['IDRiD','MAPLES']
    checks=0
    def eq(a,b):
        nonlocal checks
        assert abs(a-b)<1e-7,(a,b)
        checks+=1
    for tag in ('I27','M27'):
        for ds in ('IDRiD','MAPLES'):
            read=lambda name,series,k:float(d[name,tag,ds,series,k]['mean'])
            count=lambda name,series,k:int(d[name,tag,ds,series,k]['images'])
            g=lambda k:read('green','site_D1_delta',k)
            assert count('green','site_D1_delta','intact')==(72 if ds=='IDRiD' else 43)
            assert count('pitch','D1','all')==(74 if ds=='IDRiD' else 47)
            eq(sum(g(k) for k in ['E0','E1','E2','E3','B']),g('total'))
            eq(g('intact')-g('erased'),g('total'))
            eq(g('E3')-g('E1'),g('E3minusE1'))
            for k in ['E0','E1','E2','E3','B','all','E13']:
                v=lambda x:read('bands','D1_'+k,x)
                eq(v('common')+v('extra'),v('total'))
                eq(v('gain'),v('extra_remove')+v('without_extra_gain'))
            p=lambda k:read('pitch','D1',k)
            eq(p('all'),sum(p(k) for k in ('encoder','hops','decoder')))
            for i in range(4):
                eq(p(f'pair{i}_mean'),.5*(p(f'pair{i}_only')+p(f'pair{i}_remove')))
                eq(p(f'pair{i}_remove')-p(f'pair{i}_only'),read('pitch_context',f'H{i}','pair_difference'))
            for effect in ['n','z','delta']:
                v=lambda k:read('recombine','D1_'+effect,k)
                eq(v('mask7')-v('mask0'),v('total'))
                eq(v('total'),sum(v(k) for k in ('early','deep','decoder')))
            eq(read('screen','transfer','zoom_all'),read('recombine','D1_delta','mask7'))
            eq(read('screen','transfer','selected_vs_native')-read('screen','transfer','zoom_all'),read('screen','transfer','selected_vs_zoom'))
            for step in ['z-n','h-z']:
                eq(read('scale_link','near_3px',step),read('gradient','intact_near_3px',step))
            for i in [1,2]:
                v=lambda k:read('sampling','D1_all',k)
                eq(v(f'b{i}_raw_gain')-v('b0_raw_gain'),v(f'b{i}_raw_blur_change'))
            eq(read('operations','site_D1_loss','erase'),g('total'))
            for k in ['E1_r2','E2_pool','E3_r2']:
                eq(read('operations','site_D1_remain',k)+read('operations','site_D1_loss',k),g('total'))
                eq(read('rms_replay','site_D1_loss_change',k),0.)
                eq(read('rms_replay','D1_loss_change',k),0.)
            r=lambda k:read('step_path','E1_to_E3',k)
            eq(r('total'),sum(r(k) for k in ('pool','convolution','groupnorm','relu')))
            eq(r('total'),read('step_path','observed','E3_r2')-read('step_path','observed','E1_r2'))
            v=lambda tag0,k:float(d['weights27',tag0,ds,'D1_gain',k]['mean'])
            eq(v('I-M','total'),v('F-M','total')-v('F-I','total'))
            eq(v('I-M','total'),sum(v('I-M',k) for k in ('early','deep','decoder')))
            eq(v('F-'+tag[0],'total'),read('recombine','D1_delta','total'))
    for ds in ['IDRiD','MAPLES']:
        for m in ['D1','D0','far_recall','far_D1','dice']:
            z=lambda tag,key:float(d['recorded5',tag,ds,'all_'+key,m]['mean'])
            eq(z('avg','gain'),z('avg','z')-z('avg','n'))
            eq(z('avg','gain'),sum(z(t,'gain') for t in ['I27','I28','I29','M27','M28'])/5)
    page=(root/'atlas.html').read_text('utf8')
    assert page.count('<details ')==page.count('<svg ')==13 and page.count('<circle ')>=220
    assert '<script' not in page and 'file:///' not in page and 'https://' not in page
    for a in page.split('<svg ')[1:]:ET.fromstring('<svg '+a.split('</svg>')[0]+'</svg>')
    print('PASS',len(rows),'aggregate rows,',checks,'independent relations, 13 SVG panels.')
    return {'group_rows':len(rows),'relations':checks,'plots':13}
if __name__=='__main__':audit(Path(__file__).resolve().parent)
