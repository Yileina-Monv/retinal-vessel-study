"""Render the detailed report tables from results.csv, with no third-party package.
On Colab, before making the public aggregate, --preview uses the cloud analysis tables.
"""
import csv, math, sys
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
PREVIEW='--preview' in sys.argv
def groups():
    for d in ['IDRiD','MAPLES']:
        for t in ['I27','M27']:yield d,t
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
@lru_cache(None)
def rows(name):
    if PREVIEW:
        d=read(HERE/'continuation'/'summary'/(name+'.csv'))
    else:d=[v for v in all_rows() if v['analysis']==name]
    mapping={(v['domain'],v['tag'],v['series'],v['metric']):v for v in d}
    assert len(d)==len(mapping)
    return mapping
@lru_cache(None)
def all_rows():return read(HERE/'results.csv')
def render(label,columns,extra=None):
    def line(cells):return '| '+' | '.join(cells)+' |'
    data=[line(['来源 · 权重']+[k[0] for k in columns]),line(['---']+['---:']*len(columns))]
    for domain,tag in groups() if extra is None else extra:
        out=[domain+' · '+tag]
        for title,name,s,m,*style in columns:
            tt=tag
            if name=='weights27_scores':tt='mix';m=tag[0]*3
            a=rows(name)[domain,tt,s,m]
            assert int(a['images'])>=10
            y,l,r=(float(a[k]) for k in ['mean','lo','hi'])
            assert all(map(math.isfinite,(y,l,r)))
            if 'geom' in style:z=f'{math.exp(y):.3f}'
            elif 'pct' in style:z=f'{y:.2f}%'
            elif 'count' in style:z=a['pos']+'/'+a['images']
            elif 'signs' in style:z='/'.join(a[k] for k in ('pos','tie','neg'))
            else:z=f'{y:+.2f}'
            if 'ci' in style:z+=f'［{l:.2f}, {r:.2f}］'
            out.append(z.replace('-','−'))
        data.append(line(out))
    return '\n'.join(data)
def sections():
    return {
      'recorded':([('1×','recorded5','all_n','D1','pct'),('1.5×','recorded5','all_z','D1','pct'),
                   ('放大收益［95% 区间］','recorded5','all_gain','D1','ci'),('改善/持平/下降','recorded5','all_gain','D1','signs'),
                   ('每图至少 5 点时的收益','recorded5','min5_gain','D1','ci')],[(d,'avg') for d in ['IDRiD','MAPLES']]),
      'models':([('1×','weights27_scores','D1_n',None,'pct'),('1.5×','weights27_scores','D1_z',None,'pct'),
                 ('放大收益［95% 区间］','weights27_scores','D1_gain',None,'ci')],
                 [(d,t) for d in ['IDRiD','MAPLES'] for t in ['F0','I27','M27']]),
      'green':([(title,'green','site_D1_delta',m,*opt) for title,m,*opt in [('绿色信号的总贡献','total'),('E1','E1'),('E3','E3'),('E3 减 E1［95% 区间］','E3minusE1','ci')]],),
      'bands':([('完整放大收益','bands','D1_all','gain'),('只撤 E3 的损失','bands','D1_E3','extra_remove'),('五路一起撤的损失','bands','D1_all','extra_remove'),('撤去后剩余收益','bands','D1_all','without_extra_gain')],),
      'step':([('E1 的 R','step_path','observed','E1_r2','geom'),('E3 的 R','step_path','observed','E3_r2','geom')]+[(k,'step_path','E1_to_E3',j,'geom') for k,j in [('卷积','convolution'),('组归一化','groupnorm'),('ReLU','relu'),('最大池化','pool')]]+[('E1 等幅后 E3 的 R','step_path','E3_after_matching','E1_r2','geom')],),
      'equal':([('E1 等幅的损失','operations','site_D1_loss','E1_r2','ci'),('E2 池化后等幅的损失','operations','site_D1_loss','E2_pool','ci'),('E3 等幅的损失','operations','site_D1_loss','E3_r2','ci'),('E3 等幅后绿色贡献余量','operations','site_D1_remain','E3_r2','ci')],),
      'pitch':([('其余都疏','pitch_context','H2','pair_alone'),('其余都密','pitch_context','H2','pair_in_dense'),('两种效果之差［95% 区间］','pitch_context','H2','pair_difference','ci')],),
      'scales':([(label+' · '+measure,'scale_link',metric,key,*opts) for label,key in [('1→1.5×','z-n'),('1.5→2.25×','h-z')] for measure,metric,*opts in [('中心占比','near_3px'),('命中率','hit','ci')]],),
      'sample':([(label,'sampling','D1_all',key,*opts) for label,key,*opts in [('原图收益','b0_raw_gain'),('轻模糊引起的变化','b1_raw_blur_change','ci'),('重模糊引起的变化','b2_raw_blur_change','ci'),('降采样引起的变化','b0_sampling_change','ci'),('重模糊与降采样交互','b2_interaction','ci')]],),
      'absolute':([(label,'sampling','D1_all',key,'pct') for label,key in [('原图 1×','b0_raw_n'),('原图 1.5×','b0_raw_z'),('重模糊 1×','b2_raw_n'),('重模糊 1.5×','b2_raw_z'),('降采样 1×','b0_low_n'),('降采样 1.5×','b0_low_z')]],),
      'screen':([(label,'screen','transfer',key,*opts) for label,key,*opts in [('选择放大','zoom_fraction','count'),('全放大收益','zoom_all'),('按规则选倍率的收益','selected_vs_native'),('按规则减全放大','selected_vs_zoom','ci'),('预测绝对误差变化','mae_change','ci')]],),
    }
def outputs():
    data={}
    for name,args in sections().items():
        try:data[name]=render(name,*args)
        except FileNotFoundError:
            if not PREVIEW:raise
    return data
if __name__=='__main__':
    d=outputs()
    if '--check' in sys.argv:
        assert len(d)==11
        text=(HERE/'README.md').read_text(encoding='utf-8-sig')
        for name,t in d.items():assert t in text,name
        print('PASS',len(d),'report tables agree with the aggregate.')
    else:
        if PREVIEW:
            import json
            (HERE/'tables_preview.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8')
        for k,t in d.items():
            if '--preview' not in sys.argv or k in sys.argv[1:]:print(k,t,sep='\n')
        if PREVIEW:print('available tables',list(d))
