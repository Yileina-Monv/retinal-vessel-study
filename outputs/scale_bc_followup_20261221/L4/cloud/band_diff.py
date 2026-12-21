"""Paired difference of simultaneous five-interface withdrawal and E3 alone."""
from support import *
x=csvread(RAW/'bands_images.csv')
records=[]
for (tag,ds),q in x.groupby(['tag','domain']):
    w=q.pivot(index='uid',columns='interface',values='loss')
    for name,d in [('all_minus_E3',w['all']-w.E3),('E13_minus_E3',w.E13-w.E3),('sum_singles_minus_all',w[['E0','E1','E2','E3','B']].sum(1)-w['all'])]:
        row(records,tag,ds,'D1',name,d)
    for key in ['E0','E1','E2','E3','B','E13','all']:
        row(records,tag,ds,'D1',key,w[key])
combined('joint_band',[pd.DataFrame(records)],['D1'],['all_minus_E3','E13_minus_E3','sum_singles_minus_all'])
