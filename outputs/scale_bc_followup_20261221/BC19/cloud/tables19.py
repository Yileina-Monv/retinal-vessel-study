"""Generate research tables from the exact aggregate export. No handwritten numerical table cells."""
from pathlib import Path
from functools import lru_cache
import csv,math,sys,re,json
from decimal import Decimal, ROUND_HALF_UP
ROOT=Path('/content/share19') if Path('/content/share19/results.csv').is_file() else Path(__file__).resolve().parent.parent
D=['IDRiD','MAPLES']
T=['I27','M27']
PAIRS=[(d,t) for d in D for t in T]
ALL=[(d,t) for d in D for t in ('I27','I28','I29','M27','M28')]
AVG=[(d,'avg5') for d in D]
def rd(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
@lru_cache(None)
def matrix():
    return {(r['analysis'],r['series'],r['metric'],r['domain'],r['tag']):r for r in rd('results.csv')}
def num(x,sg=True,dec=2):
    x=float(x)
    if not math.isfinite(x):return 'NA'
    ans=(('+' if x>0 else '') if sg else '')+str(Decimal(str(x)).quantize(Decimal(1).scaleb(-dec),rounding=ROUND_HALF_UP))
    return ans.replace('-','−')
def val(analysis,series,metric,domain,tag,fmt='ci'):
    r=matrix()[(analysis,series,metric,domain,tag)]
    if fmt=='n':return r['images']
    if fmt=='pos':return r['pos']+'/'+r['images']
    if fmt=='count':return ' / '.join(r[k] for k in ['pos','tie','neg'])
    if fmt=='abs':return num(r['mean'],False)
    if fmt=='diff':return num(r['mean'])
    if fmt=='loo':return ' – '.join(num(r[k],False) for k in ['loo_min','loo_max'])
    assert fmt=='ci',fmt
    return num(r['mean'])+' ［'+num(r['lo'],False)+'，'+num(r['hi'],False)+'］'
def table(header,body):
    parts=['| '+' | '.join(header)+' |','| --- |'+' ---: |'*(len(header)-1)]
    for cells in body:
        assert len(cells)==len(header) and all('|' not in x for x in cells)
        parts.append('| '+' | '.join(cells)+' |')
    return '\n'.join(parts)
def panel(analysis,series,group,items):
    def cells(d,t):
        ans=[d+(' · '+t if t not in ('avg5','avg2','votes5') else '')]
        for h,key,*fmt in items:
            s,k=key.split('/',1) if '/' in key else (series,key)
            ans.append(val(analysis,s,k,d,t,*fmt))
        return ans
    return table(['来源'+(' · 权重' if group[0][1] not in ('avg5','avg2','votes5') else '')]+[k[0] for k in items],[cells(*p) for p in group])
def build(ordinary_only=False):
    t={}
    t['overall']=panel('scales','D1',AVG,[('图数','n','n'),('1×','n','abs'),('1.5×','z','abs'),('2.25×','h','abs'),
                       ('第一步','nz'),('第二步','zh')])
    t['byweight']=panel('scales','D1',ALL,[('第一步','nz'),('升 / 平 / 降','nz','count'),('第二步','zh'),('升 / 平 / 降','zh','count')])
    t['consensus']=panel('scales_agreement','nz',[(d,'votes5') for d in D],[('第一步全升','all5','pos'),
                       ('第一步全降','opposite5','pos'),('第二步全降','zh/all5','pos'),('两步均符合','joint/all5','pos')])
    t['sensitivity']=table(['口径','IDRiD 第一步','IDRiD 第二步','MAPLES 第一步','MAPLES 第二步'],[
        [label]+[val('scales',s,step,d,'avg5') for d in D for step in ['nz','zh']]
        for label,s in [('D0 · 仅中心','D0'),('D1 · 5‰','D1_5'),('D1 · 30‰','D1_30'),
          ('D1 · 每图至少五点','D1_min5'),('D1 · 定向点','site_D1'),('D1 · 固定阈值 0.5','fixed_D1')]])
    t['scores']=panel('scales','D1_cross',AVG,[('第一步 · 峰分','nz_target'),('第一步 · 界值','nz_cut'),('第二步 · 峰分','zh_target'),('第二步 · 界值','zh_cut')])
    t['greens']=panel('green19','site_D1',PAIRS,[('第一步 · 撤去效应','nz_withdraw'),('第一步 · 接回效应','nz_reinstate'),('第二步 · 撤去效应','zh_withdraw'),('第二步 · 接回效应','zh_reinstate')])
    t['raw_rescue']=panel('green19','site_D1',PAIRS,[('高倍恢复','rescue_response'),('低倍削弱','suppress_response'),
                         ('恢复减错位对照','rescue_specific'),('削弱减错位对照','suppress_specific')])
    t['positive']=panel('positive','site_D1',PAIRS,[('高倍恢复','rescue_response'),('低倍削弱','suppress_response'),
                         ('恢复减错位对照','rescue_specific'),('削弱减错位对照','suppress_specific')])
    t['whole']=panel('positive','site_D1',PAIRS,[('高倍恢复 · 全 E3','rescue_whole'),('低倍削弱 · 全 E3','suppress_whole')])
    av2=[(d,'avg2') for d in D]
    t['cross']=panel('residual','site_cross',av2,[('恢复 · 峰分','rescue_target'),('恢复 · 界值','rescue_cut'),
                                      ('削弱 · 峰分','suppress_target'),('削弱 · 界值','suppress_cut')])
    t['e3support']=panel('green19','site_D1',av2,[('1.5× 撤去损失','z_effect_out'),('2.25× 撤去损失','h_effect_out'),('第二步 · 原状','zh_orig'),('第二步 · 撤去后','zh_remove')])
    for kind in ['rescue','suppress']:
        def options(pairs):return [(title,kind+'_'+col) for title,col in pairs]
        t[kind]=panel('residual','site_D1',PAIRS,options([('只换 G','g'),('只换 E','e'),('两者都换','all'),('两项交互','eg_interaction')]))
        t[kind+'_spatial']=panel('residual','site_D1',PAIRS,options([('只换均值','dc'),('只换空间项','space'),('对齐 · 等强度','aligned'),('对齐减错位','alignment')]))
        t[kind+'_avg']=panel('residual','site_D1',av2,options([('G 项','g_average'),('E 项','e_average'),('E 的均值项','dc_average'),('E 的空间项','space_average')]))
    cross=[(d,tag) for d in D for tag in ['I28','I29','M28','avg3']]
    t['replication']=panel('replication','site_D1',cross,[('高倍恢复 · E','rescue_e'),('低倍削弱 · E','suppress_e'),
          ('对齐减错位 · 恢复','rescue_alignment'),('对齐减错位 · 削弱','suppress_alignment')])
    t['rep_aligned']=panel('replication','site_D1',cross,[('对齐 · 恢复','rescue_aligned'),('对齐 · 削弱','suppress_aligned'),
          ('恢复 · 均值','rescue_dc','diff'),('削弱 · 均值','suppress_dc','diff')])
    if ordinary_only:return t
    t['h2']=panel('h2','D1',AVG,[('其余都疏','sparse'),('其余都密','dense'),('环境差','gap'),('环境差升 / 平 / 降','gap','count')])
    t['h2weights']=panel('h2','D1',ALL,[('其余都疏','sparse'),('其余都密','dense'),('环境差','gap')])
    t['paths']=panel('paths','D1',PAIRS,[('环境差','gap'),('经 E3 跳接','gap_E3'),('经瓶颈 B','gap_B'),('经上采样 U2','gap_U2')])
    t['phase']=panel('phase','D1',PAIRS,[('U2 环境差','gap_actual'),('取值位置项','gap_route'),('核相位项','gap_phase'),('位置减相位','gap_route_minus_phase')])
    t['tied']=panel('phase','D1',PAIRS,[('原 U2','gap_actual'),('相位平均后','gap_tied'),('原值减平均后','gap_removed')])
    t['channel']=panel('channel','D1',PAIRS,[('候选恢复','rescue_target'),('候选削弱','suppress_target'),
            ('恢复减对照','rescue_specific'),('削弱减对照','suppress_specific')])
    t['channel_alt']=panel('channel','D1',PAIRS,[('控制组恢复','rescue_control'),('全 E3 恢复','rescue_all'),('控制组削弱','suppress_control'),('全 E3 削弱','suppress_all')])
    t['channel_states']=panel('channel','D1',PAIRS,[('疏 · 原收益','S_orig','diff'),('换入候选','S_target','diff'),('换入对照','S_control','diff'),
              ('密 · 原收益','D_orig','diff'),('换入候选','D_target','diff'),('换入对照','D_control','diff')])
    t['orders']=panel('paths','D1',PAIRS,[('E3 单开','gap_E3_only'),('E3 最后开','gap_E3_last'),('U2 单开','gap_U2_only'),('U2 最后开','gap_U2_last')])
    t['h2checks']=panel('h2','D1',AVG,[('D0','D0/gap'),('5‰','D1_5/gap'),('30‰','D1_30/gap'),('每图至少五点','D1_min5/gap')])
    scores=rd('local_to_ring.csv')
    vals={(r['tag'],r['domain'],r['direction'],r['group']):r for r in scores}
    def cs(d,t,x):
        r=vals[t,d,x,'specific']
        return [num(r['predicted_logit'],True,3),num(r['spearman'],True,3) if r['spearman'] else 'NA']
    t['local']=table(['受试来源 · 权重','图数','预估恢复差','对实际恢复差的 ρ','预估削弱差','对实际削弱差的 ρ'],
               [[d+' · '+tag,vals[tag,d,'rescue','specific']['images'],*cs(d,tag,'rescue'),*cs(d,tag,'suppress')] for d,tag in PAIRS])
    return t
def fill(t,doc):
    def replace(m):
        k=m.group(1)
        if k in t:return t[k]
        return val(*k.split(':'))
    return re.sub(r'@@([^@]+)@@',replace,doc)
def main():
    final=ROOT/'README.md'
    template=ROOT/'cloud'/'报告模板.md'
    t=build()
    natural=fill(t,(ROOT/'cloud'/'尺度模板.md').read_text(encoding='utf8'))
    assert '@@' not in natural
    if '--check' in sys.argv:assert (ROOT/'ordinary.md').read_text(encoding='utf8')==natural
    else:(ROOT/'ordinary.md').write_text(natural,encoding='utf8')
    data=fill(t,template.read_text(encoding='utf8'))
    assert '@@' not in data and data.startswith('# ')
    if '--check' in sys.argv:
        assert final.read_text(encoding='utf8')==data
        print('all displayed tables verified')
    else:
        final.write_text(data,encoding='utf8')
        print('report',len(data),'characters')
if __name__=='__main__':main()