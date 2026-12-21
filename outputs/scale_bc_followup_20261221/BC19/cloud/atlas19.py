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
    x=lambda v:255+(v-left)/(right-left)*425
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

DS=['IDRiD','MAPLES']
GROUPSET={'avg':[(d,'avg5') for d in DS], 'two':GROUPS,
          'all':[(d,t) for d in DS for t in ['I27','I28','I29','M27','M28']]}
def config():
    p='百分点'
    return [
      ('avg','普通放大 · 两步收益','同一张图先平均五份权重。最后一项把 2.25× 直接与原尺度比较。',p,
       rows('scales','D1',[('1× → 1.5×','nz'),('1.5× → 2.25×','zh'),('1× → 2.25×','nh')])),
      ('all','换权重后方向是否相同','每行单独使用一份冻结权重。在同一来源内，每份权重计算的是同一批照片。',p,
       rows('scales','D1',[('1× → 1.5×','nz'),('1.5× → 2.25×','zh')])),
      ('avg','H2 · 操作收益和所处环境','单独改动第三对池化与上采样。先以其余操作间距较疏为背景，再以其余操作较密为背景，最后比较两种收益。',p,
       rows('h2','D1',[('疏环境内改动 H2','sparse'),('密环境内改动 H2','dense'),('收益差 · 密减疏','gap')])),
      ('all','H2 · 每份权重的环境差','每份权重先算两个环境的收益再相减。同方向只表示交互可复现，不能说明哪个内部通道是原因。',p,
       rows('h2','D1',[('收益差 · 密减疏','gap')])),
      ('two','哪条路径改变了 H2 的收益','拆开池化产生的 E3 跳接、经瓶颈传递的输出和 U2 上采样。按六种切换顺序平均分配交互。下方三项相加得到首项。',p,
       rows('paths','D1',[('两环境的收益差','gap'),('E3 跳接','gap_E3'),('瓶颈 B','gap_B'),('上采样 U2','gap_U2')])),
      ('two','改变切换顺序，结论会变吗','单开指其他两条路径都保持原状态。最后开指另外两项均已改变。均报告两个环境中该步作用的差。',p,
       rows('paths','D1',[(name+label,'gap_'+x+suffix) for x,name in [('E3','E3'),('B','B'),('U2','U2')] for label,suffix in [(' 单开','_only'),(' 最后开','_last')]])),
      ('two','U2 的取值位置与核相位','改第三次上采样的间距时，取值位置和使用的卷积核相位都会变。这里在固定池化状态下拆开两项，再对两个池化状态平均。第 2 和第 3 行相加为首行。',p,
       rows('phase','D1',[('U2 收益环境差','gap_actual'),('源位置项','gap_route'),('核相位项','gap_phase'),('两项之差','gap_route_minus_phase')])),
      ('two','将 U2 的四种核相位取平均','对每个输入位置分别平均四种核相位的输出，保留取值位置的改变。最后一项为普通 U2 环境差减平均化后的环境差。',p,
       rows('phase','D1',[('原 U2','gap_actual'),('平均化 U2','gap_tied'),('前后之差','gap_removed')])),
      ('two','32 个候选通道能否解释收益反转','疏端恢复等于干预后减干预前的 H2 收益。密端削弱按相反方向计算。两项都应为正，并且在逐窗匹配扰动强度后优于对照。',p,
       rows('channel','D1',[('候选 · 疏端恢复','rescue_target'),('候选 · 密端削弱','suppress_target'),('恢复 · 候选减对照','rescue_specific'),('削弱 · 候选减对照','suppress_specific')])),
      ('two','整条跳接和匹配对照','全 E3 的干预改变 256 个通道，不与 32 通道组等量。匹配对照用另外 32 个通道。',p,
       rows('channel','D1',[('全 E3 · 恢复','rescue_all'),('对照 · 恢复','rescue_control'),('全 E3 · 削弱','suppress_all'),('对照 · 削弱','suppress_control')])),
      ('two','两步放大对 E3 中绿色信号的依赖','只统计预先选定的定向点。撤去列为原本的倍率收益减撤去后的收益。接回列为仅接回 E3 后的倍率收益减完全擦除后的收益。',p,
       rows('green19','site_D1',[('第一步 · 撤去','nz_withdraw'),('第一步 · 接回','nz_reinstate'),('第二步 · 撤去','zh_withdraw'),('第二步 · 接回','zh_reinstate')])),
      ('two','在 1.5× 与 2.25× 间互换响应','只换 E3 的绿色响应差，其他路径固定。恢复为高倍端命中增加，削弱为低倍端命中减少。错位对照把相同的改动沿通道轴平移一半。',p,
       rows('green19','site_D1',[('高倍恢复','rescue_response'),('低倍削弱','suppress_response'),('恢复减错位对照','rescue_specific'),('削弱减错位对照','suppress_specific')])),
      ('two','保持 E3 非负再交换绿色响应','将负值截断后，在原激活与非负端点之间移动，候选和错位对照逐窗、逐倍率等强。',p,
       rows('positive','site_D1',[('高倍恢复','rescue_response'),('低倍削弱','suppress_response'),('恢复减错位对照','rescue_specific'),('削弱减错位对照','suppress_specific')])),
      ('two','拆开指定绿色响应与剩余 E3','G 只表示局部擦除引起的 E3 变化。E 是擦除后仍有的 E3 激活。改变同一共同频带，接收端其余接口都不动。',p,
       rows('residual','site_D1',[('高倍恢复 · G','rescue_g'),('高倍恢复 · E','rescue_e'),('低倍削弱 · G','suppress_g'),('低倍削弱 · E','suppress_e')])),
      ('two','改变均值还是改变具体位置','将 E 改变量分成各通道内的常数和去均值的空间变化。对齐减错位的比较逐窗匹配改动强度。',p,
       rows('residual','site_D1',[('恢复 · 只改均值','rescue_dc'),('恢复 · 空间项','rescue_space'),('恢复 · 对齐减错位','rescue_alignment'),('削弱 · 对齐减错位','suppress_alignment')])),
      ('all','位置干预能否在其余权重重复','前两份主权重 I27 与 M27 用来发现现象。固定同一处理后，I28、I29、M28 追加复验。每行用同来源照片的相同定向点。',p,
       rows('replication','site_D1',[('高倍恢复 · E','rescue_e'),('低倍削弱 · E','suppress_e'),('恢复 · 对齐减错位','rescue_alignment'),('削弱 · 对齐减错位','suppress_alignment')])),
      ('avg','分数和临界值分别改变了什么','在同一张图内交叉替换目标峰分和背景临界值，两种替换顺序取平均。交叉状态不保证满足原预算，分解仅说明命中如何变化。',p,
       rows('scales','D1_cross',[('第一步 · 目标峰分','nz_target'),('第一步 · 背景界值','nz_cut'),('第二步 · 目标峰分','zh_target'),('第二步 · 背景界值','zh_cut')])),
      ('avg','去掉定位容差或更改误报预算','D0 只计中心。另两项分别把每千格误报预算改为 5 和 30。',p,
       [(k+label,'scales',s,step) for k,step in [('第一步','nz'),('第二步','zh')] for label,s in [(' · D0','D0'),(' · 5‰','D1_5'),(' · 30‰','D1_30')]])]
def render(partial=False):
    blocks=[];nav=[]
    for i,(short,title,note,unit,items) in enumerate(config(),1):
        if partial and any(not (S/(name+'.csv')).exists() for _,name,_,_ in items):continue
        groups=GROUPSET[short]
        f=figure(items,unit,groups)
        estimand='几何均值的相对变化' if unit=='相对变化（%）' else '均值'
        blocks.append(f'<details id="view{i}"'+(' open' if i==1 else '')+f'><summary><small>{i:02d}</small><span>{title}</span><b>＋</b></summary><p>{note}</p><h4>按图配对 · {unit} · 点为{estimand}，横线为 95% 区间</h4><div class="plot">{f}</div><p class="src">对应 results.csv 的 analysis 列　'+', '.join(sorted(set(k for _,k,_,_ in items)))+'</p></details>')
        nav.append(short)
        if not partial and i in [1,3,5,7,9]:
            (Path('/content/share19')/f'comparison{i}.svg').write_text(f,encoding='utf8')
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
    </style></head><body><div class="wrap"><header><small>PR #26　/　COLAB · NVIDIA L4</small><h1>放大到哪一步，收益开始回落？</h1>
    <p>同一张照片、同一份权重，比较两个倍率或两种内部操作。点表示配对差值，横线是按图重抽样的 95% 区间。点击各节查看数值。D1 允许中心或上下左右一格命中，D0 只计中心，误报预算为每千格环区 15 格。</p>
    <p>普通放大使用 384 像素原图视野。H2 指共同网格上的第三对池化与上采样。疏、密指其他运算的间距。两种实验回答不同问题。</p></header>
    <article>'''+''.join(blocks)+'''</article><footer>avg5 先把五份权重的得分在图内平均，再跨照片汇总。区间来自 20,000 次按图配对重抽样，未调整多重比较。五份权重共享照片，不能相加图数。MAPLES 缺 60 张，使用的是已恢复的 138 张。曾经参与微调或研究的照片不具备独立验证资格。<br>标记为“撤去”的比较保留瓶颈分支和其余接口，标记为“接回”的比较以擦除绿色后的分支为接收方。所有读数仅表示本网络和本批照片中的干预。</footer></div></body></html>'''
    class Basic(HTMLParser):
        def __init__(self):super().__init__();self.n=0;self.svg=0
        def handle_starttag(self,tag,attrs):
            if tag=='details':self.n+=1
            if tag=='circle':self.svg+=1
            assert tag not in ('script','iframe','img','object','embed')
    ch=Basic();ch.feed(page)
    assert ch.n==len(blocks) and ch.svg>0
    if not partial:assert ch.n==len(config())
    assert 'nan<' not in page and 'inf<' not in page
    p=Path('/content/BC19_preview.html' if partial else '/content/share19/atlas.html')
    p.write_text(page,encoding='utf-8')
    print(p.name,p.stat().st_size,'sections',ch.n,'intervals',ch.svg,flush=True)
if __name__=='__main__':render('--partial' in sys.argv)