"""Post-hoc interaction of each pitch change with the remaining network."""
from support import *
q=csvread(RAW/'pitch_images.csv')
out=[]
for (tag,ds,j),d in q.groupby(['tag','domain','stage']):
    a=d.set_index('uid')
    for op in ['pair','pool','up']:
        u='' if op=='pair' else op+'_'
        row(out,tag,ds,'H'+str(j),op+'_alone',a[u+'only'])
        row(out,tag,ds,'H'+str(j),op+'_in_dense',a[u+'remove'])
        row(out,tag,ds,'H'+str(j),op+'_difference',a[u+'remove']-a[u+'only'])
    row(out,tag,ds,'H'+str(j),'dense_pool_vs_up',a.pool_remove-a.up_remove)
    row(out,tag,ds,'H'+str(j),'only_pool_vs_up',a.pool_only-a.up_only)
combined('pitch_context',[pd.DataFrame(out)],['H2'],['pair_alone','pair_in_dense','pair_difference','dense_pool_vs_up'])