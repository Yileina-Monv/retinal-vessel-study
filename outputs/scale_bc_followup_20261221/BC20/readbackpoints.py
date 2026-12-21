from photo20 import *
from point import pieces,HOME
rb=frame20(HOME/'rescue_by_photo.csv')
cb=rb[(rb.endpoint=='D1')&(rb.scope=='oriented')].set_index(['uid','tag'])
for st in ['residual','confirm19']:
    for (tag,uid,dom),p,x,c in pieces(st):
        rec=cb.loc[(uid,tag),:]
        total=lost=saved=both=back=delta=0
        for i in p:
            a,b,h,z=[bool(x[k][1,i]>c[k]) for k in ('z_orig','h_orig','h_e','z_e')]
            total+=1
            lost+=a and not b
            saved+=a and not b and h
            back+=a and not b and not z
            both+=a and not b and h and not z
            delta+=int(h)-int(b)
        assert (total,lost,saved,back,both)==tuple(rec[['n','n_L','e_num_saved','e_num_back','e_num_both']])
        assert abs(delta/total-rec.e_net)<1.e-10
ss=['baseline','rescue','match']
tmp=[]
for k in ss:
    c=frame20(HOME/(k+'_summary.csv'))
    if k=='baseline':m=['z','h','lost','new','net']
    elif k=='rescue':m=['e_net','e_harm_z','e_rel_l','e_both_l','e_on_l','e_on_m','e_on_hits','specific_rel_l','specific_net','g_net','g_rel_l','e_h_score_part','e_h_cut_part']
    else:
        c=c[c.cal==.25]
        m=['e_diff','specific_diff','coverage']
    a=c[c.metric.isin(m)&c.endpoint.isin(['D1','D0'])].copy()
    a['series']=k
    tmp.append(a)
    if k!='baseline':
        g=a[(a.scope=='oriented')&(a.endpoint=='D1')].pivot_table(index=['domain','weight'],columns='metric',values='mean')
        print(g[[k for k in ['e_net','e_harm_z','e_rel_l','e_both_l','specific_rel_l','e_diff','specific_diff'] if k in g]].round(2).to_string())
save20(pd.concat(tmp,ignore_index=True),BASE/'points_main.csv')
print('independent pointwise recount passed',len(cb))
