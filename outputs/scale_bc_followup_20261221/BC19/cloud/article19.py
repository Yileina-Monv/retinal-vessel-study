"""Self-contained chapter on the ordinary scaling experiments. Text, graphs and data stay local."""
import csv,sys,re,json,hashlib,math,html
from pathlib import Path
import tables19 as T
from markdown_it import MarkdownIt
from bs4 import BeautifulSoup
from xml.etree import ElementTree as ET

def bands(what):
    if what=='scale':
        args=[('1× → 1.5×','scales','nz'),('1.5× → 2.25×','scales','zh')]
        tag='avg5';metric='D1'
        title='按照片平均的命中率变化'
        note='五份冻结权重 · IDRiD 74 张，MAPLES 47 张'
    else:
        args=[('高倍恢复优势','replication','rescue_alignment'),('低倍削弱优势','replication','suppress_alignment')]
        tag='avg3';metric='site_D1'
        title='相同改动强度下，对齐比错位多改变多少？'
        note='只统计 I28、I29、M28 · 定向点所在的 72 张和 43 张照片'
    vals=[[T.matrix()[key,metric,a,ds,tag] for ds in T.D] for _,key,a in args]
    lo,hi=-15.,20.
    x=lambda v:185+452*(float(v)-lo)/(hi-lo)
    def txt(a,b,s,color='#17384b',size=15,anchor='start',weight=480):
        return f'<text x="{a}" y="{b}" fill="{color}" font-weight="{weight}" font-size="{size}" text-anchor="{anchor}">{html.escape(s)}</text>'
    f=['<svg viewBox="0 0 916 280" role="img" xmlns="http://www.w3.org/2000/svg"><title>'+title+'</title>']
    for i in range(-15,21,5):
        px=x(i);c='#69808b' if i==0 else '#dce6ea'
        f.append(f'<line x1="{px}" x2="{px}" y1="25" y2="246" stroke="{c}" stroke-width="{1.5 if i==0 else 1}"/>')
        f.append(txt(px,269,str(i),'#506875',14,'middle'))
    f.append(txt(905,16,'百分点   [95% 区间]','#5d707c',14,'end'))
    for j,(name,*_) in enumerate(args):
        y=30+j*115
        f.append(txt(5,y,name,size=16,weight=700))
        for k,(ds,r,cl) in enumerate(zip(T.D,vals[j],['#165e83','#a24b18'])):
            yy=y+34+38*k
            a,b,c=[x(r[key]) for key in ['lo','mean','hi']]
            assert 180<=a<=b<=c<=645
            f.append(txt(19,yy+5,ds,cl))
            f.append(f'<path stroke="{cl}" stroke-width="2.4" fill="none" d="M{a} {yy}H{c}M{a} {yy-5}v10M{c} {yy-5}v10"/>')
            f.append(f'<circle cx="{b}" cy="{yy}" r="6" fill="{cl}" stroke="white" stroke-width="1.5"/>')
            f.append(txt(729,yy+5,T.num(r['mean']),cl,16,'end',720))
            f.append(txt(905,yy+5,'['+T.num(r['lo'],False)+', '+T.num(r['hi'],False)+']','#365263',15,'end'))
    f.append('</svg>')
    svg=''.join(f);ET.fromstring(svg)
    return '<figure><h4>'+title+'</h4><div class="plot">'+svg+'</div><figcaption>'+note+'。圆点为均值，横线为 95% 按图重抽样区间。</figcaption></figure>'
def make(doc):
    # All cross-file references also have a plain-text explanation in the article.
    doc=re.sub(r'\[([^\]]+)\]\((?!https://)[^)]+\)',r'\1',doc)
    doc=re.sub(r'\$([^\n$]+)\$',lambda m:'<i>'+html.escape(m.group(1).replace(r'\rho','ρ'))+'</i>',doc)
    doc=doc.replace('**对齐减错位**','**对齐减错位**')
    s=MarkdownIt('commonmark',{'html':True}).enable('table').render(doc)
    for section in ['scale','cross']:
        mark='<!--figure-'+section+'-->'
        assert s.count(mark)==1
        s=s.replace(mark,bands(section))
    s=s.replace('<table>','<div class="matrix" tabindex="0"><table>').replace('</table>','</table></div>')
    s=s.replace('<h2>','<h2>')
    s=s.replace('<h1>','<header><div class="kicker">RETINAL VESSELS　/　PR 26　/　01</div><h1>').replace('</h1>','</h1>',1)
    s=s.replace('</p>','</p></header>',1)
    heads=['实验口径','现象与复现','绿色与 E3','结论边界']
    assert s.count('<h2>')==len(heads)
    for i in range(4):s=s.replace('<h2>',f'<h2 id="s{i}">',1)
    nav=''.join(f'<a href="#s{i}">{v}</a>' for i,v in enumerate(heads))
    s=s.replace('</header>','</header><nav>'+nav+'</nav>',1)
    page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>放大到 2.25 倍，为什么又漏掉一些细血管？</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f5;color:#193743;margin:0;font-family:"Microsoft Yahei","PingFang SC",system-ui,sans-serif;line-height:1.88;font-size:16px}
main{margin:36px auto 56px;max-width:1100px;padding:0 52px 46px;background:#fff;box-shadow:0 8px 32px #1433440a}
header{margin:0 -52px;padding:40px 52px 32px;background:#133e50;color:white}
header p{font-size:14px;color:#c0d9de;margin:0}.kicker{color:#89d8c6;font-size:13px;letter-spacing:.16em}
nav{border-bottom:1px solid #cddde2;margin-bottom:32px;display:flex;flex-wrap:wrap;gap:10px 30px;padding:16px 0}
a{color:#126554;text-decoration-thickness:1px;text-underline-offset:4px}nav a{font-weight:600;text-decoration:none;font-size:15px}a:hover{text-decoration:underline}
h1{font-size:clamp(26px,4vw,36px);line-height:1.46;margin:.38em 0}h2{margin:46px 0 18px;padding-top:21px;border-top:2px solid #1e786e;font-size:25px;line-height:1.5}
h3{color:#145e63;margin:32px 0 12px;font-size:20px;line-height:1.5}p,li{max-width:940px}strong{font-weight:700;color:#0e4d65}
li{margin:10px 0}ul{padding-left:1.5em}p{margin:13px 0}figure{border:1px solid #c6d9df;padding:18px 20px;background:#f8fbfc;margin:24px 0}
figure h4{margin:0 0 10px;font-size:18px}figcaption{color:#496672;font-size:14px}.plot,.matrix{max-width:100%;overflow:auto}
svg{width:100%;min-width:710px;font-variant-numeric:tabular-nums}.matrix{margin:17px 0;border-bottom:1px solid #c3d6db}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:9px 11px;border-bottom:1px solid #e3ebed}tr:nth-child(even){background:#f4f8f8}th{background:#e6f0f1;color:#164657}
td:first-child,th:first-child{text-align:left;font-weight:600;position:sticky;left:0;background:#f2f6f6}th:first-child{background:#e6f0f1}
details{margin:21px 0;border:1px solid #cbdde0;padding:12px 17px}summary{color:#115f61;cursor:pointer;font-weight:630}details[open] summary{margin-bottom:15px}
footer{font-size:13px;margin-top:34px;color:#506d79;border-top:1px solid #d7e3e6;padding-top:16px}
@media(max-width:800px){main{margin:0 auto;padding:0 18px 30px}header{margin:0 -18px;padding:27px 18px}h2{font-size:22px}body{font-size:15px}figure{padding:14px 10px}details{padding:10px}}
@media print{main{margin:0;padding:0;box-shadow:none}body{background:white;font-size:10pt}header{color:#12394a;background:white;padding:0;margin:0}header p{color:#405863}nav{display:none}svg{min-width:0}table{font-size:8pt;white-space:normal}th,td{padding:4px}.plot,.matrix{overflow:visible}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}}
</style></head><body><main>'''+s+'''<footer>只展示群体统计。Colab 单张 NVIDIA L4 · 既有冻结权重 · 无新增训练 · 2026-12-19</footer></main></body></html>'''
    soup=BeautifulSoup(page,'html.parser')
    assert not soup.find_all(['script','iframe','img','object','embed','link','form'])
    assert len(soup.find_all('svg'))==2 and len(soup.find_all('circle'))==8
    assert len(soup.find_all('table'))>=16 and len(soup.find_all('details'))>=3
    assert not any(mark in soup.get_text() for mark in ['@@','**','$','nan','<summary>'])
    assert all(link['href'].startswith(('#s','https://github.com/Yileina-Monv/retinal-vessel-study/pull/26')) for link in soup.find_all('a'))
    for t in soup.find_all('table'):
        heads=len(t.find_all('th'))
        assert heads>=3 and all(len(row.find_all('td'))==heads for row in t.find('tbody').find_all('tr'))
    print(len(soup.find_all('table')),'tables',len(soup.find_all('details')),'expanders',len(soup.find_all('svg')),'plots')
    return page

def chapter(folder,template):
    T.ROOT=folder;T.matrix.cache_clear()
    text=T.fill(T.build(ordinary_only=True),template.read_text(encoding='utf-8'))
    assert '@@' not in text
    target=folder/'ordinary.md'
    if target.exists():assert target.read_text(encoding='utf8')==text
    else:target.write_text(text,encoding='utf8')
    page=make(text)
    fname=folder/'ordinary.html';fname.write_text(page,encoding='utf8')
    return fname
def early():
    base=Path('/content')
    out=base/'ordinary_chapter';out.mkdir(exist_ok=True)
    tabs=['scales','scales_agreement','green19','positive','residual','replication']
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as buf:
        w=csv.writer(buf)
        for i,k in enumerate(tabs):
            with (base/'continuation/summary'/f'{k}.csv').open(encoding='utf-8-sig',newline='') as src:
                r=csv.reader(src);h=next(r)
                if i==0:w.writerow(['analysis',*h])
                for line in r:
                    assert int(line[h.index('images')])>=10
                    w.writerow([k,*line])
    f=chapter(out,base/'尺度模板.md')
    for p in [f,out/'ordinary.md']:
        name=base/('BC19_ordinary.html' if p.suffix=='.html' else 'BC19_ordinary.txt')
        name.write_bytes(p.read_bytes())
        print(name.name,hashlib.sha256(name.read_bytes()).hexdigest(),name.stat().st_size)
if __name__=='__main__':
    if '--early' in sys.argv:early()
    else:
        folder=Path('/content/share19')
        path=chapter(folder,folder/'cloud/尺度模板.md')
        original=Path('/content/BC19_ordinary.html')
        if original.exists():assert path.read_bytes()==original.read_bytes()
        print('ordinary chapter checked',flush=True)