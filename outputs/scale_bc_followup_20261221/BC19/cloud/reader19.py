"""One offline reading copy, built only from audited public rows and the signed-off chapters."""
from pathlib import Path
import re,html,json
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from xml.etree import ElementTree as ET
import atlas19 as A

root=Path('/content/share19')
def math(s):
    s=s.replace(r'\rho','ρ').replace(r'\qquad','　　').replace('2^3','2³').replace("'",'′')
    s=html.escape(s).replace('-','−')
    s=re.sub(r'_\{([SD],[01])\}',r'<sub>\1</sub>',s)
    s=re.sub('_([SD])',r'<sub>\1</sub>',s)
    return s
def main():
    src=(root/'README.md').read_text(encoding='utf8')
    doc=(root/'ordinary.html').read_text(encoding='utf8')
    part=BeautifulSoup(doc,'html.parser')
    css=part.style.get_text()
    # The offline reading copy includes its own graphics and the whole scale chapter.
    src=src.split('<!--repository-only-->')[0]
    src=re.sub(r'\[([^\]]+)\]\((?!https://)[^)]+\)',r'\1',src)
    src=re.sub(r'\$\$(.*?)\$\$',lambda m:'<p class="equation">'+math(m[1])+'</p>',src)
    src=re.sub(r'\$([^\n$]+)\$',lambda m:'<i>'+math(m[1])+'</i>',src)
    doc1=MarkdownIt('commonmark',{'html':True}).enable('table').render(src)
    doc1=doc1.replace('<table>','<div class="matrix" tabindex="0"><table>').replace('</table>','</table></div>')
    for mark,key,series,items,groups,name in [
        ('overview','h2','D1',[('H2 · 疏环境','sparse'),('H2 · 密环境','dense'),('两环境收益差','gap')],[(d,'avg5') for d in ['IDRiD','MAPLES']],'同一个间距改动，换个环境效果如何？'),
        ('channel','channel','D1',[('疏端恢复 · 候选减对照','rescue_specific'),('密端削弱 · 候选减对照','suppress_specific')],A.GROUPS,'候选通道是否比等强度对照更有效？')]:
        ph='<!--plot-'+mark+'-->'
        assert doc1.count(ph)==1
        svg=A.figure(A.rows(key,series,items),'百分点',groups)
        ET.fromstring(svg)
        doc1=doc1.replace(ph,'<figure><h4>'+name+'</h4><div class="plot">'+svg+'</div><figcaption>点为配对均值，线为 95% 按照片重抽区间。单位为百分点。</figcaption></figure>')
    m=BeautifulSoup(doc1,'html.parser')
    headline=m.h1.get_text()
    m.h1.decompose()
    main='<header><div class="kicker">RETINAL VESSELS　/　PR 26　/　B + C</div><h1>'+html.escape(headline)+'</h1><p>Colab · NVIDIA L4　　2026-12-19　　五份冻结权重</p></header>'
    nav='<nav><a href="#h">H2 操作</a><a href="#groups">通道复核</a><a href="#ordinary">普通倍率</a><a href="#g">绿色与 E3</a><a href="#repeat">换权重复验</a></nav>'
    m.find('h2',string=re.compile('同一个 H2'))['id']='h'
    m.find('h3',string=re.compile('局部预测'))['id']='groups'
    # Re-use the verified ordinary chapter, without duplicating the shared methods.
    content=part.main.decode_contents()
    cut=content.index('<h2 id="s1">')
    chapter=content[cut:content.index('<footer>')]
    guide=part.find_all('figure')[0]
    chapter=chapter.replace('id="s1"','id="ordinary"').replace('id="s2"','id="g"')
    chapter=chapter.replace('<h3>把位置干预固定下来','<h3 id="repeat">把位置干预固定下来')
    appendix='<hr><h4 class="kicker2">附篇　/　普通倍率与位置干预</h4>'+str(guide)+chapter
    page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(headline)+'</title><style>'+css+'''
    .equation{background:#f2f7f8;text-align:center;padding:13px 16px;font-family:Georgia,serif;font-size:18px}hr{margin:64px 0 25px;border:none;border-top:4px solid #17445a}
    .kicker2{color:#197261;font-size:17px}.formula,sub{font-family:Georgia,serif}h2,h3{scroll-margin-top:24px}
    </style></head><body><main>'''+main+nav+str(m)+appendix+'<footer>PR #26　·　2026-12-19　·　仅汇总统计　·　探索性模型研究</footer></main></body></html>'
    page=page.replace('viewbox=', 'viewBox=')
    parsed=BeautifulSoup(page,'html.parser')
    assert not parsed.find_all(['script','iframe','img','object','link','form','embed'])
    assert len(parsed.find_all('svg'))==4 and len(parsed.find_all('h1'))==1
    assert not any(t in parsed.get_text() for t in ['@@','**','$','_S','_D','\\rho','nan<'])
    ids=[x['id'] for x in parsed.find_all(id=True)]
    assert len(set(ids))==len(ids)
    for node in parsed.find_all('a'):
        ref=node['href']
        assert ref.startswith('https://github.com/Yileina-Monv/retinal-vessel-study/pull/26') or (ref.startswith('#') and ref[1:] in ids)
    for t in parsed.find_all('table'):
        n=len(t.find_all('th'))
        assert n>=3 and all(len(tr.find_all('td'))==n for tr in t.find('tbody').find_all('tr'))
    (root/'study.html').write_text(page,encoding='utf8')
    print('offline article checked',len(parsed.find_all('table')),'tables',len(parsed.find_all('details')),'details',len(ids),'anchors')
if __name__=='__main__':main()