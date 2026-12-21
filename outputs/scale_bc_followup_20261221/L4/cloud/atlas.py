"""A standalone, no-script overview of paired results with the current photo denominators."""
from pathlib import Path
import pandas as pd,math,html,sys
from functools import lru_cache
from html.parser import HTMLParser
S=Path('/content/continuation/summary')
GROUPS=[('IDRiD','I27'),('IDRiD','M27'),('MAPLES','I27'),('MAPLES','M27')]
COLORS=['#125A81','#078575','#9D5418','#754390']
@lru_cache(None)
def csv(name):return pd.read_csv(S/(name+'.csv'))
def get(name,domain,tag,series,metric):
    f=csv(name)
    t=f[(f['tag']==tag)&(f['domain']==domain)&(f.series==series)&(f.metric==metric)]
    if len(t)!=1:raise ValueError((name,domain,tag,series,metric,len(t)))
    d=t.iloc[0]
    assert all(math.isfinite(d[k]) for k in ['mean','lo','hi'])
    return d
def key(s):return html.escape(str(s))
def figure(items,unit,group=GROUPS):
    vals=[[get(name,d,t,series,metric) for d,t in group] for _,name,series,metric in items]
    if unit=='相对变化（%）':
        vals=[[r.copy() for r in batch] for batch in vals]
        for batch in vals:
            for r in batch:
                for k in ('mean','lo','hi'):r[k]=100*math.expm1(r[k])
    lo=min(0,min(r.lo for batch in vals for r in batch))
    hi=max(0,max(r.hi for batch in vals for r in batch))
    if hi<=lo:hi=1
    size=(hi-lo)/5
    step=10**math.floor(math.log10(size))
    step*=next(v for v in [1,2,2.5,5,10] if v*step>=size)
    left=math.floor(lo/step)*step;right=math.ceil(hi/step)*step
    hunit=28*len(group)+38
    H=hunit*len(items)+80
    x=lambda v:240+(v-left)/(right-left)*442
    f=[f'<svg viewBox="0 0 1010 {H}" role="img" aria-label="配对均值和区间，单位{key(unit)}" xmlns="http://www.w3.org/2000/svg">']
    def text(x0,y,a,anc='start',col='#203b4b',weight='400',size=15):
        f.append(f'<text x="{x0:.1f}" y="{y}" fill="{col}" text-anchor="{anc}" font-weight="{weight}" font-size="{size}">{key(a)}</text>')
    for j in range(len(items)):
        f.append(f'<rect x="0" y="{j*hunit+42}" width="1010" height="{hunit-3}" rx="6" fill="{("#f2f6f7" if j%2==0 else "#fafbf9")}"/>')
    for i in range(round((right-left)/step)+1):
        val=left+i*step;pos=x(val)
        f.append(f'<line x1="{pos}" y1="36" x2="{pos}" y2="{H-39}" stroke="{("#8299a4" if abs(val)<1e-8 else "#d9e1e3")}" stroke-width="{(1.6 if abs(val)<1e-8 else .9)}" />')
        text(pos,25,f'{val:g}','middle','#5b7180',size=14)
        text(pos,H-12,f'{val:g}','middle','#5b7180',size=14)
    text(16,25,'照片来源 · 对照',weight='600')
    text(762,25,'均值','end',weight='600')
    text(861,25,'95% 区间','middle',weight='600')
    text(981,25,'图数','end',weight='600')
    for j,(item,batch) in enumerate(zip(items,vals)):
        y=66+j*hunit;text(15,y,item[0],weight='650',size=16)
        for k,((domain,tag),r) in enumerate(zip(group,batch)):
            y+=28;col=COLORS[k%4]
            text(27,y,domain+' · '+('I27 → M27' if tag=='I-M' else tag),col=col,weight='500')
            pts=(x(r.lo),x(r['mean']),x(r.hi));yy=y-5
            a,b,c=pts
            f.append(f'<g><title>{domain} {tag} · {key(item[0])} · {r["mean"]:.4f} [{r.lo:.4f}, {r.hi:.4f}] {key(unit)}</title>')
            f.append(f'<path d="M{a} {yy}H{c} M{a} {yy-4}v8 M{c} {yy-4}v8" stroke-width="2.4" stroke="{col}" fill="none" stroke-linecap="round"/><circle cx="{b}" cy="{yy}" r="5" fill="{col}" stroke="white" stroke-width="1.5"/></g>')
            prec=3 if unit in ['logit','像素','log 比值'] else 2
            text(762,y,f'{r["mean"]:+.{prec}f}','end',col,'600')
            text(860,y,f'[{r.lo:.{prec}f}, {r.hi:.{prec}f}]','middle',size=14)
            text(981,y,str(int(r.images)),'end')
    return ''.join(f)+'</svg>'
def rows(name,series,fields):
    return [(label,name,series,metric) for label,metric in fields]
def config():
    g=[
    ('绿色信号','绿色差异经哪些接口改变命中？','填平局部绿色残差后，逐路接回原图分支。按全部 120 种次序平均新增贡献。主读数是 1.5× 减 1× 的命中增量，测量限于有方向的干预点。','百分点',rows('green','site_D1_delta',[('五路合计','total'),('浅层 E1','E1'),('深层 E3','E3'),('E3 减 E1','E3minusE1'),('五路与原分组的 E3 差','new_minus_old_E3')])),
    ('全部频带','放大网格新增的空间频带是否必需？','移除指保留同窗口原网格可表达的余弦模式，撤下放大网格额外的高频成分。正值表示移除后放大收益下降。五路通过联合干预测量，各路单项不可相加。','百分点',
     [('完整放大增益','bands','D1_all','gain')]+[(f'{k} 移除损失','bands','D1_'+k,'extra_remove') for k in ['E0','E1','E2','E3','B']]+[('五路联合移除损失','bands','D1_all','extra_remove'),('五路移除后剩余增益','bands','D1_all','without_extra_gain')]),
    ('分段权重','微调改变了哪些尺度响应？','比较 FIVES 起点和两份微调模型的整图 D1 增量。三段按 6 种改变顺序平均。混合后的权重属于诊断条件，未用于重训或选模型。','百分点',rows('recombine','D1_delta',[('FIVES 起点的放大收益','mask0'),('微调后的放大收益','mask7'),('微调改变的收益','total'),('浅层编码的贡献','early'),('深层编码的贡献','deep'),('解码及输出的贡献','decoder')])),
    ('输入导数','绿色梯度有多集中？','中心 logit 对原始 RGB 求导。比较半径 3 个原图像素内绿色梯度平方能量占比的变化。每张图先平均位置，单位为占比的百分点变化。','百分点',
     [(a+' · '+b,'gradient',s+'_near_3px',metric) for a,s in [('原图','intact'),('填平后','erased')] for b,metric in [('1.5× 减 1×','z-n'),('2.25× 减 1.5×','h-z')]]),
    ('局部间距','局部分差在各级怎样改变？','原脚本每图最多 4 个点，共 377 个位置。保持同一 3 倍网格，单独改变一对池化及对应的转置卷积。两种改变方向取平均，正值代表目标和邻近背景的 logit 分差增大。','logit',rows('lattice','gap_z',[(f'第 {i+1} 级 H{i}',f'hop{i}_mean') for i in range(4)])),
    ('整圈间距','只改变一对间距，整环命中会增加吗？','固定全部采样位置，比较间距 2 和 3。同一层从两端分别做替换，取两种边际效果的均值。H0 最浅，H3 最深。局部和整圈图的单位不同。','百分点',rows('pitch','D1',[(f'第 {i+1} 级 H{i}',f'pair{i}_mean') for i in range(4)])),
    ('逐段等幅','把两倍率的绿色响应调成一样强，会损失多少收益？','每个窗口中，单独把当前层原图和填平图的激活差缩至两倍率较小的均方根，再向下运行。正值表示干预点的放大收益下降。各次干预独立进行。','百分点',rows('operations','site_D1_loss',[(f'E{i} 第二次激活后',f'E{i}_r2') for i in range(4)]+[('瓶颈第二次激活后','E4_r2')])),
    ('模糊与采样','光学模糊和降采样怎样改变放大收益？','在同一窗口上分别改变额外高斯模糊的标准差、是否抗混叠降采样到 2/3。负值表示该操作使 1.5 倍相对于 1 倍的优势变小，两种倍率的绝对表现需另看。','百分点',rows('sampling','D1_all',[('原图放大收益','b0_raw_gain'),('轻模糊后收益变化','b1_raw_blur_change'),('重模糊后收益变化','b2_raw_blur_change'),('单独降采样的变化','b0_sampling_change'),('重模糊与降采样交互','b2_interaction')])),
    ('提前选倍率','另一域拟合的规则能否优于全图放大？','规则只看原始 RGB 的宽、高、亮度和空间细节。只在另一照片来源拟合，固定系数，估计增量大于零时选 1.5 倍。此处是探索性跨域检查。','百分点',rows('screen','transfer',[('始终放大相对原尺度','zoom_all'),('按规则相对原尺度','selected_vs_native'),('按规则相对全部放大','selected_vs_zoom'),('相对恒定预测的误差变化','mae_change')]))
    ]
    g.extend([
    ('三种倍率','中心敏感度增加时，同一批点更容易命中吗？','看到导数结果后补测 2.25 倍。使用同样的 806 个位置，每次都按整环背景重新定界。比较图内命中率，不把响应强弱直接当作检出。','百分点',rows('scale_link','hit',[('1.5× 减 1× 的命中率','z-n'),('2.25× 减 1.5× 的命中率','h-z')]))
    ])
    g.append(('H2 与其余层','H2 单独改动与在全网加密时的作用相同吗？','H2 是从浅到深第三对池化和转置卷积。先将其他操作都设为较粗间距，再全设为较密间距，两次都把 H2 从 3 改为 2。“整圈间距”图使用这两个效应的平均。这里将它们分开，并对每张照片先做差。','百分点',rows('pitch_context','H2',[('仅加密 H2','pair_alone'),('其余都密时加密 H2','pair_in_dense'),('两个效应之差','pair_difference')])))
    g.append(('分步响应','E1 到 E3 之间，哪些运算进一步加强绿色响应？','局部 192 像素窗内，先求原图和填平图的特征差的均方根，再比较放大与原尺度之比。沿 E1 输出到 E3 输出的 14 步将各类运算的倍率因子相乘。图示这些因子的几何均值相对 1 的百分比变化，零表示该组不改变两倍率之比。各项按因子相乘，不能直接相加。这是事后分解。','相对变化（%）',rows('step_path','E1_to_E3',[('卷积','convolution'),('组归一化','groupnorm'),('激活','relu'),('最大池化','pool'),('E1 到 E3 合计','total')])))
    g.append(('两套权重','换用 M27 后，放大收益的差异来自哪几段权重？','从 I27 到 M27，在同一张照片内比较整图放大收益。用三段的全部六种替换顺序分配差异。负值表示 M27 的放大收益较小。要判断最终表现，还需看两种尺度各自的成绩。','百分点',rows('weights27','D1_gain',[('整体变化','total'),('E0 和 E1','early'),('E2 至瓶颈','deep'),('解码与输出','decoder')])))
    return g
def render(partial=False):
    blocks=[];nav=[]
    for i,(short,title,note,unit,items) in enumerate(config(),1):
        if partial and any(not (S/(name+'.csv')).exists() for _,name,_,_ in items):continue
        groups=[('IDRiD','I-M'),('MAPLES','I-M')] if short=='两套权重' else GROUPS
        f=figure(items,unit,groups)
        estimand='几何均值的相对变化' if unit=='相对变化（%）' else '均值'
        blocks.append(f'<details id="view{i}"'+(' open' if i==1 else '')+f'><summary><small>{i:02d}</small><span>{title}</span><b>＋</b></summary><p>{note}</p><h4>按图配对 · {unit} · 点为{estimand}，横线为 95% 区间</h4><div class="plot">{f}</div><p class="src">对应 results.csv 的 analysis 列　'+', '.join(sorted(set(k for _,k,_,_ in items)))+'</p></details>')
        nav.append(short)
        if i==1:(Path('/content')/'PR26_L4_green.svg').write_text(f,encoding='utf8')
    page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>PR #26 · 尺度与细血管</title><style>
    *{box-sizing:border-box}body{font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;color:#163447;background:#eff3f3;margin:0;line-height:1.75}
    .wrap{max-width:1140px;margin:0 auto;padding:42px 24px}header{padding:36px 38px;background:#103749;color:white;border-radius:16px}
    h1{font-size:clamp(24px,4vw,38px);line-height:1.35;margin:12px 0}header p{color:#deebf0;margin:14px 0 0;max-width:800px}header small{letter-spacing:.12em;color:#a4ddd4}
    article{margin:20px 0;background:white;border-radius:14px;padding:12px 30px}details{border-bottom:1px solid #dbe4e7;padding:12px 0}
    details:last-child{border-bottom:0}summary{cursor:pointer;list-style:none;display:flex;gap:16px;align-items:center;font-size:20px;font-weight:650;padding:8px 0;line-height:1.5}
    summary small{font-size:15px;color:#217c70}summary b{margin-left:auto;font-size:22px;color:#217c70}details[open] summary b{transform:rotate(45deg)}
    p{max-width:900px;color:#425968}.plot{overflow:auto}svg{min-width:830px;width:100%;font-variant-numeric:tabular-nums}h4,.src,footer{font-size:14px;color:#4b6877;font-weight:450}
    footer{max-width:990px}.src{font-family:monospace}summary:hover{color:#067769}@media(max-width:600px){.wrap{padding:16px 10px}article,header{padding:16px}summary{font-size:17px}}
    @media print{body{background:white}.wrap{padding:0}header{color:#163447;background:white;padding:0}header p,header small{color:#163447}details{break-before:page}svg{min-width:0}summary b{display:none}}
    </style></head><body><div class="wrap"><header><small>PR #26　/　COLAB · NVIDIA L4</small><h1>放大后，哪些细血管更容易被找回？</h1>
    <p>81 张 IDRiD 和 138 张 MAPLES。每种颜色对应一组照片和权重。点击各行标题查看比较，下方图数是该分析的实际分母。D1 表示按相同误报预算，允许上下左右各偏一格时的细血管命中率。放大收益为 1.5× 减 1×。</p></header>
    <article>'''+''.join(blocks)+'''</article><footer>同一张照片在各条件下配对。点先在图内平均，按图重抽样 20,000 次。未经多重比较校正。照片可能用于既往微调与探索，缺少原研究中的 60 张 MAPLES。不能视作独立验证。<br>图中只使用群体汇总。表格中 I27 与 M27 对应两份固定权重，不能把两份权重的样本数相加。</footer></div></body></html>'''
    class Basic(HTMLParser):
        def __init__(self):super().__init__();self.n=0;self.svg=0
        def handle_starttag(self,tag,attrs):
            if tag=='details':self.n+=1
            if tag=='circle':self.svg+=1
            assert tag not in ('script','iframe','img','object','embed')
    ch=Basic();ch.feed(page)
    assert ch.n==len(blocks) and ch.svg>0
    if not partial:assert ch.n==13
    assert 'nan<' not in page and 'inf<' not in page
    p=Path('/content')/('PR26_L4_preview.html' if partial else 'PR26_L4_results.html')
    p.write_text(page,encoding='utf-8')
    print(p.name,p.stat().st_size,'sections',ch.n,'intervals',ch.svg,flush=True)
if __name__=='__main__':render('--partial' in sys.argv)
