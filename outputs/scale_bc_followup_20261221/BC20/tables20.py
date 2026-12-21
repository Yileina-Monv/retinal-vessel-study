"""Curated research tables. Refuse incomplete collections except when '--stage' requests a live audit."""
from photo20 import *
import argparse
SUM=BASE/'continuation'/'summary'
def rows(stage):
    c=[]
    def add(key,src,where,metrics,scale=1):
        fn=src if isinstance(src,Path) else SUM/stage/(src+'_summary.csv')
        g=frame20(fn)
        for k,v in where.items():g=g[g[k]==v]
        for m in metrics.split():
            a=g[g.metric==m].copy()
            if len(a)==0:raise ValueError((fn,where,m))
            assert not a.duplicated(['domain','weight']).any()
            a['series']=key
            a['stage']=stage
            a['code']=key+'.'+m
            a['source']=fn.relative_to(BASE).as_posix()
            if scale==-1:
                a['mean']=-a['mean']
                a['median']=-a['median']
                a['lo'],a['hi']=-a['hi'],-a['lo']
                a['pos'],a['neg']=a['neg'],a['pos']
            c.append(a[['code','stage','series','metric','weight','domain','unit','mean','lo','hi','images','total','pos','neg','ties','median','source']])
    if stage=='point20':
        for endpoint in ['D1','D0']:
            add('at_'+endpoint,BASE/'point20'/'rescue_summary.csv',dict(scope='oriented',endpoint=endpoint),
                'z h h_minus_z lost new miss stable e_net e_fixed_rel_l e_rel_l e_rel_m e_back_l e_both_l e_on_l e_on_m e_on_hits g_net g_rel_l aligned_net shifted_net aligned_rel_l shifted_rel_l specific_net specific_rel_l specific_both_l e_h_score_part e_h_cut_part')
            add('reverse_'+endpoint,BASE/'point20'/'rescue_summary.csv',dict(scope='oriented',endpoint=endpoint),
                'e_harm_z g_harm_z aligned_harm_z shifted_harm_z specific_harm_z',-1)
        for cal in [.10,.25,.50]:
            add('match'+str(int(cal*100)),BASE/'point20'/'match_summary.csv',dict(scope='oriented',endpoint='D1',cal=cal),
                'coverage e_L e_M e_diff g_diff aligned_diff shifted_diff specific_diff distance bias e_delta')
    elif stage=='space20':
        for s in ['all','oriented']:
            add('geom_'+s,'geometry',dict(scope=s),
                'z_D0 h_D0 z_D1 h_D1 z_D3 h_D3 net_D0 net_D1 net_D2 net_D3 gap_change_D3 rehit_D3 lost_D1 new_D1 score cut margin')
        add('adj','adjacency',{},'net_pair_D1 net_gap_D1 net_triple_D1 net_straddle_D1 net_pair_D0 net_gap_D0 save_pair_D1')
        for g in ['all','lost']:
            add('line_'+g,'profile',dict(subset=g),
               'net_peak net_center net_disp net_offset_penalty net_rel_peak net_peak_margin net_width net_center_contrast net_peak_above h_orig_low h_orig_off_hit h_orig_near_hit save_peak save_width save_disp')
        for end in ['D1','D0']:
            for op,sign in [('rescue',1),('reverse',-1)]:
                names='e space tan normal rot_a rot_b toward away inner outer core rim local remote core_avg rim_avg local_avg remote_avg tan_minus_normal rot_a_minus_rot_b toward_minus_away inner_minus_outer'
                add(op+'_'+end,'direction',dict(scope='oriented',endpoint=end),' '.join(op+'_'+m for m in names.split()),sign)
    elif stage=='focused20':
        for k in ['all','lost','rescued','unrescued']:
            add('width_'+k,'width',dict(kind=k),'over_width over_width0 over_width1 over_width_rate return_width return_width_rate return_peak return_disp return_rel_peak return_wider')
        for k in 'hz':
            add('local_'+k,'swap',dict(arm=k),'local_net local_score local_cut local_fixed remote_net remote_score remote_cut innerdiff_net innerdiff_score innerdiff_cut',1 if k=='h' else -1)
        for k in ['e','space','local','remote','inner','outer']:
            add('same_'+k,'sites',dict(kind=k),'on_l on_m on_hits rel_l back_l both_l')
    elif stage=='route21':
        from route_stats21 import SHORT,POINTSHORT
        for ep in ['D1','site_D1','site_D0','D0','D1_5','D1_30']:
            add('route21_'+ep,'effects',dict(endpoint=ep),' '.join(['net']+SHORT))
        for level in ['all','oriented']:
            keys=[k for k in POINTSHORT if level=='oriented' or 'cross' not in k]
            add('route21_'+level,'point_group',dict(scope=level),' '.join(keys))
    elif stage=='overlap21':
        add('overlap','overlap',{},'net lost direct_of_L pool_of_L either_of_L R_of_L T_of_L local_of_L local_only_of_L local_only_reverse_of_L real_only_of_L real_only_reverse_of_L h_vs_orig_rate z_vs_orig_rate h_vs_shift_rate z_vs_shift_rate h_vs_perm_rate z_vs_perm_rate h_vs_orig_fixed z_vs_orig_fixed h_vs_orig_prob0 z_vs_orig_prob0 h_vs_orig_prob1 z_vs_orig_prob1')
        for label in ('L','R','T'):
            add('remain_'+label,'conditional',dict(subset=label),'local_saved local_both real_saved real_both shift_saved perm_saved over_shift_saved over_perm_saved over_shift_both over_perm_both')
    elif stage in ['phase20','grid20','kernel20','readout20','content20']:
        from contrasts20 import SHORT
        for ep in ['D1','site_D1','D0','D1_5','D1_30']:
            add(stage+'_'+ep,'effects',dict(endpoint=ep),' '.join(SHORT[stage]))
        if stage=='content20':mx='real_rel_l real_both_l real_score real_cut shift_rel_l perm_rel_l both_rel_l vs_shift_rel_l vs_perm_rel_l vs_both_rel_l'
        elif stage=='phase20':mx='h_pool_flip z_pool_flip extra_flip h_s16_any_flip h_pool_any_L h_pool_frequency_L pool_rel_l pool_on_l pool_on_m pool_on_hits tie_rel_l Pavg_rel_l'
        elif stage=='kernel20':mx='change_all_rel_l sham_all_rel_l change_E3_rel_l sham_E3_rel_l change_E3skip_rel_l sham_E3skip_rel_l'
        elif stage=='readout20':mx='direct_rel_l direct_on_l direct_on_m direct_on_hits direct_score direct_cut'
        else:mx='lost grid_lost ordinary_still_lost grid_was_lost jaccard agree_z agree_h enc_rel_l conv_rel_l enc_original_lost_delta conv_original_lost_delta swap_rel_l'
        for k in ['all','oriented']:add(stage+'_'+k,'point_group',dict(scope=k),mx)
    else:raise ValueError(stage)
    frame=pd.concat(c,ignore_index=True)
    assert not frame.duplicated(['code','domain','weight']).any()
    assert set(frame.domain)=={'IDRiD','MAPLES'}
    return frame
def write_tables(stages,only):
    parts=[]
    for stage in stages:
        d=rows(stage)
        print(stage,len(d),'weights',d.weight.unique().tolist())
        if not only:assert len(d[d.weight=='avg5'])==d.code.nunique()*2
        save20(d,SUM/'selected'/(stage+'.csv'))
        parts.append(d)
    if only:return
    df=pd.concat(parts,ignore_index=True)
    assert not df.duplicated(['code','domain','weight']).any()
    save20(df,BASE/'BC20_summary.csv')
    # Summary sheet for changes on both domains and the separate confirmation weights.
    small=df[df.weight.isin(['avg5','first2','check3'])].copy()
    small['val']=[f'{m:+.2f} [{a:.2f}, {b:.2f}] ({int(n)}/{int(t)})' if n>1 else 'NA' if not n else f'{m:+.2f} (1/{int(t)})'
                for m,a,b,n,t in zip(small['mean'],small.lo,small.hi,small.images,small.total)]
    wide=small.pivot(index=['stage','code','unit'],columns=['domain','weight'],values='val')
    wide.columns=['_'.join(a) for a in wide.columns]
    wide=wide[['IDRiD_avg5','IDRiD_first2','IDRiD_check3','MAPLES_avg5','MAPLES_first2','MAPLES_check3']]
    save20(wide.reset_index(),BASE/'BC20_overview.csv')
    print('delivered',len(df),len(wide))
if __name__=='__main__':
    stages=['point20','space20','focused20','content20','overlap21','phase20','readout20','kernel20','grid20']
    if (SUM/'route21'/'effects_summary.csv').exists():stages.append('route21')
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=stages,nargs='+')
    args=p.parse_args()
    write_tables(args.stage or stages,bool(args.stage))
