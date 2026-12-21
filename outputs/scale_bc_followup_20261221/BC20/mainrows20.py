"""Readable Chinese comparison sheet with denominators. Signs mirror the named contrast."""
from photo20 import *
KEYS=[
 ('现象','全部近区','2.25× 减 1.5×，只取中心','geom_all.net_D0'),
 ('现象','全部近区','2.25× 减 1.5×，中心和四邻','geom_all.net_D1'),
 ('现象','全部近区','2.25× 减 1.5×，半径 3 格','geom_all.net_D3'),
 ('现象','全部近区','将查找范围放宽，D3 差减 D1 差','geom_all.gap_change_D3'),
 ('现象','相邻对','两端同时命中的变化','adj.net_pair_D1'),
 ('现象','内部点','仅中间漏检的变化','adj.net_gap_D1'),
 ('定位','定向点','2.25× 减 1.5×，中心和四邻','geom_oriented.net_D1'),
 ('定位','定向点','两端都有定义的法线半高宽变化','line_all.net_width'),
 ('定位','定向点','法线峰离中心的绝对偏移变化','line_all.net_disp'),
 ('定位','丢失的定向点','2.25× 法线峰未过界的比例','line_lost.h_orig_low'),
 ('分量','定向点','向 2.25× 送入 1.5× 的 E','at_D1.e_net'),
 ('分量','定向点','向 1.5× 送入 2.25× 的 E','reverse_D1.e_harm_z'),
 ('分量','定向点','向 2.25× 送入 1.5× 的 G','at_D1.g_net'),
 ('分量','丢失的定向点','换 E 后救回率','at_D1.e_rel_l'),
 ('分量','丢失的定向点','换 E 后同点双向成立的比例','at_D1.e_both_l'),
 ('分量','同图距界值匹配点','换 E 的救回率，丢失组减一直漏组','match25.e_diff'),
 ('空间','定向点','向 2.25× 送入半径 12 格内的空间改动','rescue_D1.rescue_local'),
 ('空间','定向点','向 1.5× 送入半径 12 格内的空间改动','reverse_D1.reverse_local'),
 ('空间','定向点','向 2.25× 送入半径 12 格外的空间改动','rescue_D1.rescue_remote'),
 ('空间','定向点','2.25× 等幅内圈减外圈','rescue_D1.rescue_inner_minus_outer'),
 ('空间','定向点','1.5× 等幅内圈减外圈','reverse_D1.reverse_inner_minus_outer'),
 ('空间','定向点','2.25× 等幅切向减法向','rescue_D1.rescue_tan_minus_normal'),
 ('空间','定向点','2.25× 等幅向出血区域减背离出血区域','rescue_D1.rescue_toward_minus_away'),
 ('空间','丢失的定向点','只换局部后救回率','same_local.rel_l'),
 ('空间','丢失的定向点','只换局部后同点双向成立的比例','same_local.both_l'),
 ('空间','丢失的定向点','只换其余位置后救回率','same_remote.rel_l'),
 ('同位置内容','定向点','2.25× 逐格等幅，正确供体减原态','content20_site_D1.hgain_real'),
 ('同位置内容','定向点','1.5× 逐格等幅，正确供体减原态','content20_site_D1.zgain_real'),
 ('同位置内容','定向点','2.25× 逐格等幅，正确减来源错位','content20_site_D1.h_position'),
 ('同位置内容','定向点','2.25× 逐格等幅，正确减通道置换','content20_site_D1.h_channels'),
 ('同位置内容','定向点','1.5× 逐格等幅，正确减来源错位','content20_site_D1.z_position'),
 ('同位置内容','定向点','1.5× 逐格等幅，正确减通道置换','content20_site_D1.z_channels'),
 ('同位置内容','丢失的定向点','正确供体逐格等幅后救回率','content20_oriented.real_rel_l'),
 ('同位置内容','丢失的定向点','正确供体逐格等幅后同点双向成立的比例','content20_oriented.real_both_l'),
 ('逐点交集','丢失的定向点','两项读出或起点处理均未救回的比例','overlap.R_of_L'),
 ('逐点交集','丢失的定向点','仅局部 E3 救回，两项对照未救回的比例','overlap.local_only_of_L'),
 ('逐点交集','丢失的定向点','仅局部 E3 救回且反向也丢失的比例','overlap.local_only_reverse_of_L'),
 ('逐点交集','两项对照都未救回的丢失点','局部 E3 救回率','remain_R.local_saved'),
 ('逐点交集','两项对照都未救回的丢失点','逐格等幅正确配对的救回率','remain_R.real_saved'),
 ('逐点交集','两项对照都未救回的丢失点','逐格等幅正确配对的救回率减来源错位','remain_R.over_shift_saved'),
 ('逐点交集','两项对照都未救回的丢失点','逐格等幅正确配对的救回率减组内换通道','remain_R.over_perm_saved'),
 ('读出','全部近区','高分辨率直接读数，2.25× 改变','readout20_D1.hgain_direct'),
 ('读出','全部近区','高分辨率直接读数，1.5× 改变','readout20_D1.zgain_direct'),
 ('读出','全部近区','高分辨率直接读数的额外改善，高倍减中倍','readout20_D1.extra_direct'),
 ('读出','全部近区','高分辨率输出直接读数的倍率差','readout20_D1.net_direct'),
 ('读出','全部近区','精确面积积分的倍率差','readout20_D1.net_exact'),
 ('读出','全部近区','像素内取最大的倍率差','readout20_D1.net_max'),
 ('相位','全部近区','2.25× 十种起点概率平均减原态','phase20_D1.hgain_pool'),
 ('相位','全部近区','1.5× 十种起点概率平均减原态','phase20_D1.zgain_pool'),
 ('相位','全部近区','十种起点融合的额外改善，高倍减中倍','phase20_D1.extra_pool'),
 ('相位','全部近区','P2 到 U2 改起点融合的额外改善','phase20_D1.extra_Pavg'),
 ('相位','全部近区','2.25× U2 核相位取平均减原态','phase20_D1.hgain_tie'),
 ('相位','全部近区','1.5× U2 核相位取平均减原态','phase20_D1.zgain_tie'),
 ('相位','全部近区','U2 核相位取平均的额外改善','phase20_D1.extra_tie'),
 ('普通卷积','全部近区','编码器向外扩，2.25× 改动减原态','kernel20_D1.h_all_raw'),
 ('普通卷积','全部近区','编码器向外扩，2.25× 改动减平滑对照','kernel20_D1.h_all_vs_sham'),
 ('普通卷积','全部近区','编码器向内缩，1.5× 原态减改动','kernel20_D1.z_all_raw'),
 ('普通卷积','全部近区','编码器向内缩，1.5× 平滑对照减改动','kernel20_D1.z_all_vs_sham'),
 ('普通卷积','全部近区','只改 E0 和 E1，2.25× 改动减原态','kernel20_D1.h_early_raw'),
 ('普通卷积','全部近区','只改 E0 和 E1，2.25× 改动减平滑对照','kernel20_D1.h_early_vs_sham'),
 ('普通卷积','全部近区','只改 E0 和 E1，1.5× 原态减改动','kernel20_D1.z_early_raw'),
 ('普通卷积','全部近区','只改 E0 和 E1，1.5× 平滑对照减改动','kernel20_D1.z_early_vs_sham'),
 ('普通卷积','全部近区','只改 E2 到瓶颈，2.25× 改动减原态','kernel20_D1.h_deep_raw'),
 ('普通卷积','全部近区','E3 向内缩，1.5× 原态减改动','kernel20_D1.z_E3_raw'),
 ('普通卷积','全部近区','E3 向内缩，1.5× 平滑对照减改动','kernel20_D1.z_E3_vs_sham'),
 ('普通卷积','全部近区','E3 向外扩，2.25× 改动减原态','kernel20_D1.h_E3_raw'),
 ('普通卷积','全部近区','E3 向外扩，2.25× 改动减平滑对照','kernel20_D1.h_E3_vs_sham'),
 ('共同网格','全部近区','共享归一化，间隔 2 减间隔 3','grid20_D1.g_net'),
 ('共同网格','全部近区','独立相位归一化，间隔 2 减间隔 3','grid20_D1.sep_net'),
 ('共同网格','普通丢失点','在共同网格也丢失的比例','grid20_all.ordinary_still_lost'),
 ('共同网格','共同网格丢失点','在普通推理也丢失的比例','grid20_all.grid_was_lost'),
 ('共同网格','全部近区','只更换 E3 跳接，间隔 2 干预减原态','grid20_D1.h_swap'),
 ('共同网格','全部近区','只更换 E3 跳接，间隔 3 原态减干预','grid20_D1.z_swap'),
 ('共同网格','全部近区','只改卷积间距，G323 减 G222','grid20_D1.h_conv'),
 ('共同网格','全部近区','只改卷积间距，G333 减 G232','grid20_D1.z_conv'),
 ('共同网格','全部近区','只改采样跳距，G232 减 G222','grid20_D1.h_hop'),
 ('共同网格','全部近区','只改采样跳距，G333 减 G323','grid20_D1.z_hop'),
 ('共同网格','全部近区','编码卷积贡献，六条路径平均','grid20_D1.share_enc'),
 ('共同网格','全部近区','池化和上采样贡献，六条路径平均','grid20_D1.share_hop'),
 ('共同网格','全部近区','解码卷积贡献，六条路径平均','grid20_D1.share_dec')]
def main():
    x=frame20(BASE/'BC20_summary.csv').set_index(['code','domain','weight'])
    assert x.index.is_unique
    rows=[]
    entries=KEYS.copy()
    if 'route21_D1.net' in x.index.get_level_values('code'):
        for k,desc in [('h_expand_raw','2.25×，间距 1.5 减原态'),('z_expand_raw','1.5×，间距 1.5 减原态'),
                       ('extra_expand_raw','同样使用间距 1.5，高倍的额外改善'),
                       ('extra_expand_adj','同样使用间距 1.5，高倍的额外改善扣除平滑对照'),
                       ('extra_shrink_raw','同样使用间距 2/3，高倍的额外改善')]:
            entries.append(('早段同间距检验','全部近区',desc,'route21_D1.'+k))
        changes=[('solo3','只传 E3 跳接'),('last3','在其余信号均改后再传 E3'),('without3','保留旧 E3，传其他输入'),
                 ('share_shallow','E0 至 E2 跳接平均贡献'),('share_three','E3 跳接平均贡献'),('share_bottleneck','瓶颈平均贡献')]
        for p,scale in [('h','2.25×'),('z','1.5×')]:
            for k,desc in changes:
                for op,ref in [('raw','相对原态'),('adj','扣除平滑对照')]:
                    entries.append(('早段传播','全部近区',scale+' '+desc+'，'+ref,'route21_D1.'+p+'_'+op+'_'+k))
            for k,desc in [('Eonly','E 变化'),('Gonly','G 变化'),('localE','局部 E 空间变化')]:
                entries.append(('早段传播','定向点',scale+' 仅传早段造成的 '+desc+'，相对原态','route21_site_D1.'+p+'_raw_'+k))
        for k,desc in [('full_saved','早段全改后救回率'),('only_saved','早段改变仅送 E3 跳接的救回率'),
                       ('joint_saved','全改、仅送 E3 均能救回的比例'),('depends3','全改能救回但撤回 E3 即失效的比例')]:
            entries.append(('早段传播','丢失的全部近区点',desc,'route21_all.raw_'+k))
    for title,pop,cmp,key in entries:
        for dom in ['IDRiD','MAPLES']:
            def get(k):return x.loc[(key,dom,k),:]
            u=get('avg5')
            def value(v):
                if v.images<2:return '分母不足'
                return f"{v['mean']:+.2f} [{v.lo:.2f}, {v.hi:.2f}]"
            unit='格' if u.unit=='raw' else '%' if cmp.endswith(('比例','救回率')) else '百分点'
            rows.append(dict(问题=title,范围=pop,对比=cmp,来源=dom,单位=unit,五权重均值与区间=value(u),有效照片数=int(u.images),
                候选照片数=int(u.total),图均差正=int(u.pos),图均差负=int(u.neg),持平=int(u.ties),
                两份主权重=value(get('first2')),主权重有效图=int(get('first2').images),三份复验权重=value(get('check3')),
                复验权重有效图=int(get('check3').images),索引=key))
    save20(pd.DataFrame(rows),BASE/'BC20_重点结果.csv')
    print('readable contrasts',len(rows))
if __name__=='__main__':main()
