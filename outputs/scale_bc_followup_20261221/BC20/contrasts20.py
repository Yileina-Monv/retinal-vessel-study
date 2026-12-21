"""Within-photo contrasts only. Output units are supplied by the caller."""
from itertools import product,permutations
import numpy as np
K=(1,4,8,16)
STAGES=['all','early','deep','E3','E3skip','E3b']
def basic(v):
    return dict(z=v['z_orig'],h=v['h_orig'],net=v['h_orig']-v['z_orig'])
def treatment(t,v,key,z,h):
    z0,h0=t['z'],t['h']
    t['hgain_'+key]=h-h0
    t['zgain_'+key]=z-z0
    t['extra_'+key]=h-h0-z+z0
    t['net_'+key]=h-z
    return t
def phase20(v):
    t=basic(v)
    for k in ['pool','tie','Pavg']+['s'+str(j)+'_avg' for j in K]:
        treatment(t,v,k,v['z_'+k],v['h_'+k])
    for k in ['P']+['s'+str(j)+'_' for j in K]:
        avg={}
        for p in 'zh':
            scores=[v[p+'_'+k+str(q)] for q in range(1,4)]
            avg[p]=sum(scores)/3
            for j,s in enumerate(scores,1):t[p+'_shift_'+k+str(j)]=s-t[p]
            name='Pavg' if k=='P' else k+'avg'
            t[p+'_fuse_minus_mean_'+k.rstrip('_')]=v[p+'_'+name]-(sum(scores)+t[p])/4
        treatment(t,v,'mean_'+k.rstrip('_'),avg['z'],avg['h'])
    for k in K[:-1]:
        for m in ['extra_','hgain_','zgain_']:
            t[m+'s'+str(k)+'_vs_cycle']=t[m+'s'+str(k)+'_avg']-t[m+'s16_avg']
    return t
def kernel20(v):
    t=basic(v)
    for p in 'zh':t[p+'_zero']=v[p+'_zero']-t[p]
    for level in STAGES:
        for k,sgn in [('h',1.),('z',-1.)]:
            change,sham,opposite=[v[k+'_'+op+'_'+level] for op in ['change','sham','opposite']]
            for key,s in [('raw',change-t[k]),('sham',sham-t[k]),('opposite',opposite-t[k]),('vs_sham',change-sham),('vs_opp',change-opposite)]:
                t[k+'_'+level+'_'+key]=s*sgn
    for p,sign in [('h',1.),('z',-1.)]:
        for key in ['raw','vs_sham','vs_opp']:
            all_=t[p+'_E3_'+key]
            skip=t[p+'_E3skip_'+key]
            b=t[p+'_E3b_'+key]
            t[p+'_E3inter_'+key]=all_-skip-b
            t[p+'_skip_avg_'+key]=.5*(all_+skip-b)
            t[p+'_b_avg_'+key]=.5*(all_-skip+b)
            t[p+'_earlydeep_inter_'+key]=t[p+'_all_'+key]-t[p+'_early_'+key]-t[p+'_deep_'+key]
    return t
def grid20(v):
    t=basic(v)
    d=v['G222'];s=v['G333']
    t['g_z']=s;t['g_h']=d;t['g_net']=d-s
    t['sep_z']=v['sep3'];t['sep_h']=v['sep2'];t['sep_net']=v['sep2']-v['sep3']
    t['sep_gap_change']=t['sep_net']-t['net']
    t['shared_gap_change']=t['g_net']-t['sep_net']
    t['overall_gap_change']=t['g_net']-t['net']
    for k in ['enc','hop','dec','conv','swap','rest','H2']:
        hi,lo={'enc':('G322','G233'),'hop':('G232','G323'),'dec':('G223','G332'),
               'conv':('G323','G232'),'swap':('swap2_skip','swap3_skip'),'rest':('swap3_skip','swap2_skip'),
               'H2':('U23','U32')}[k]
        t['h_'+k]=v[hi]-d
        t['z_'+k]=s-v[lo]
        t['avg_'+k]=(t['h_'+k]+t['z_'+k])/2
    for p,k,sign,ref in [(2,'h',1.,d),(3,'z',-1.,s)]:
        a=sign*(v[f'enc{p}_skip']-ref)
        b=sign*(v[f'enc{p}_rest']-ref)
        u=t[k+'_enc']
        t[k+'_enc_skip']=a;t[k+'_enc_rest']=b
        t[k+'_enc_skip_avg']=(u+a-b)*.5
        t[k+'_enc_rest_avg']=(u-a+b)*.5
        t[k+'_enc_inter']=u-a-b
        t[k+'_conv_inter']=t[k+'_conv']-t[k+'_enc']-t[k+'_dec']
        for q in (2,3):
            u0=v[f'U{p}{q}'] if q!=p else ref
            t[f'tie_{p}{q}']=v[f'U{p}{q}_tie']-u0
        t[k+'_tie']=t[f'tie_{p}{p}']
        t[k+'_H2_tie']=v[f'U{p}3_tie']-v[f'U{p}2_tie']
        t[k+'_H2_shift']=t[k+'_H2_tie']-t[k+'_H2']
    t['tie_extra']=t['h_tie']-t['z_tie']
    t['net_tie']=v['U22_tie']-v['U33_tie']
    for q in (2,3):t[f'tie_extra_{q}']=t[f'tie_2{q}']-t[f'tie_3{q}']
    t['interaction_H2']=t['h_H2']-t['z_H2']
    t['interaction_H2_tie']=t['h_H2_tie']-t['z_H2_tie']
    t['interaction_change']=t['interaction_H2_tie']-t['interaction_H2']
    keys=['enc','hop','dec']
    def val(bits):return v['G'+''.join(map(str,bits))]
    for i,key in enumerate(keys):
        other=[j for j in range(3) if j!=i]
        delta=[]
        for a,b in product([2,3],repeat=2):
            z=[2,2,2];z[other[0]]=a;z[other[1]]=b
            low=val(z)
            z[i]=3
            delta.append(val(z)-low)
            t[f'{key}_fixed{a}{b}']=delta[-1]
        t['main_'+key]=sum(delta)*.25
        t['share_'+key]=0.
    for order in permutations(range(3)):
        z=[2,2,2];prev=d
        for i in order:
            z[i]=3
            y=val(z)
            t['share_'+keys[i]]+=(y-prev)/6.
            prev=y
    if np.isfinite(d) and np.isfinite(s):
        assert abs(sum(t['share_'+k] for k in keys)-(s-d))<1.e-8
        assert abs(t['avg_swap']+t['avg_rest']-(s-d))<1.e-8
        assert abs(t['avg_conv']+t['avg_hop']-(s-d))<1.e-8
    return t
READS=['direct','exact','centre','max']
def readout20(v):
    t=basic(v)
    for k in READS:treatment(t,v,k,v['z_'+k],v['h_'+k])
    return t
CONTENTS=['local','real','shift','perm','both']
def content20(v):
    t=basic(v)
    for k in CONTENTS:treatment(t,v,k,v['z_'+k],v['h_'+k])
    for p in 'zh':
        real,shift,perm,both=[v[p+'_'+k] for k in CONTENTS[1:]]
        t[p+'_position']=real-shift
        t[p+'_channels']=real-perm
        t[p+'_joint']=real-both
        t[p+'_position_avg']=.5*(real-shift+perm-both)
        t[p+'_channels_avg']=.5*(real-perm+shift-both)
        t[p+'_interaction']=real-shift-perm+both
    return t
def operators(stage):
    if stage=='content20':return [('z_orig','h_orig','z_'+k,'h_'+k,k) for k in CONTENTS]
    if stage=='readout20':return [('z_orig','h_orig','z_'+k,'h_'+k,k) for k in READS]
    if stage=='phase20':
        return [('z_orig','h_orig','z_'+n,'h_'+n,n) for n in ['pool','tie','Pavg']+[f's{k}_avg' for k in K]]
    if stage=='grid20':
        return [('G333','G222',u,v,lab) for lab,u,v in [('enc','G233','G322'),('hop','G323','G232'),('dec','G332','G223'),
                         ('conv','G232','G323'),('swap','swap3_skip','swap2_skip'),('enc_skip','enc3_skip','enc2_skip'),
                         ('H2','U32','U23'),('tie','U33_tie','U22_tie')]]
    if stage=='kernel20':
        return [('z_orig','h_orig',f'z_{method}_{lev}',f'h_{method}_{lev}',method+'_'+lev) for lev in STAGES for method in ['change','sham']]
    raise ValueError(stage)
SHORT={'phase20':['net','hgain_pool','zgain_pool','extra_pool','net_pool','hgain_s1_avg','extra_s1_avg','hgain_s4_avg','extra_s4_avg',
                 'hgain_s8_avg','extra_s8_avg','hgain_s16_avg','extra_s16_avg','hgain_Pavg','zgain_Pavg','extra_Pavg','hgain_tie','zgain_tie','extra_tie'],
       'kernel20':['net','h_zero','z_zero']+[p+'_'+lev+'_'+k for lev in STAGES for p in 'hz' for k in ['raw','vs_sham','vs_opp']],
       'grid20':['net','sep_net','g_net','sep_gap_change','shared_gap_change','overall_gap_change']+
           [p+'_'+k for k in ['enc','hop','dec','conv','swap','enc_skip','H2'] for p in 'hz']+
           ['share_enc','share_hop','share_dec','avg_conv','avg_swap','avg_rest','h_tie','z_tie','tie_extra','net_tie','interaction_H2','interaction_H2_tie','interaction_change']}
SHORT['readout20']=['net']+[a+'_'+k for k in READS for a in ['hgain','zgain','extra','net']]
SHORT['content20']=['net']+[p+'gain_'+k for p in 'hz' for k in CONTENTS]+[p+'_'+k for p in 'hz' for k in ['position','channels','joint','interaction']]
