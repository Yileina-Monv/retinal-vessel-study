"""Path-specific effects of the same-scale E0-E1 pitch intervention. Signed after minus before on both arms."""
from photo20 import *
from itertools import permutations
import effect20 as base
from overlap21 import aggregate
base.SIZE['route21']=46
CK=base.CK
OUT=base.META/'summary'/'route21'
PATHS={4:'shallow',2:'three',1:'bottleneck'}
OPERATORS={'change':'raw','sham':'sham'}
MEASURES='full without3 solo3 last3 share_shallow share_three share_bottleneck Eonly Gonly localE'.split()
SHORT=[p+'_'+op+'_'+k for p in 'hz' for op in ['raw','adj'] for k in MEASURES]
SHORT+=[side+'_'+r+'_'+k for side in ('h','z','extra') for r in ('expand','shrink') for k in ('raw','sham','adj')]
SITE_METRICS='full_saved only_saved joint_saved depends3 both3 full_both full_cross only_cross dep_cross E_cross localE_cross'.split()
POINTSHORT=[op+'_'+k for op in ['raw','sham','adj'] for k in SITE_METRICS]
def effects(row):
    ret={'net':row['h_orig']-row['z_orig']}
    for p in 'hz':
        m=row[p+'_orig']
        cache={}
        for method,op in OPERATORS.items():
            key=p+'_'+method+'_'
            v=[m]+[row[key+str(i)] for i in range(1,8)]
            dat={'full':v[7]-m,'without3':v[5]-m,'solo3':v[2]-m,'last3':v[7]-v[5],
                 'solo_shallow':v[4]-m,'last_shallow':v[7]-v[3],'solo_bottleneck':v[1]-m,'last_bottleneck':v[7]-v[6],
                 'Eonly':row[key+'E']-m,'Gonly':row[key+'G']-m,'localE':row[key+'localE']-m}
            dat['inter3']=dat['last3']-dat['solo3']
            dat['interEG']=dat['solo3']-dat['Eonly']-dat['Gonly']
            for i in PATHS:dat['share_'+PATHS[i]]=0.
            for seq in permutations(PATHS):
                state=0
                for bit in seq:
                    dat['share_'+PATHS[bit]]+=(v[state|bit]-v[state])/6
                    state|=bit
            assert abs(sum(dat['share_'+k] for k in PATHS.values())-dat['full'])<1.e-9
            formula=((v[2]-v[0])+(v[7]-v[5]))/3+((v[3]-v[1])+(v[6]-v[4]))/6
            assert abs(formula-dat['share_three'])<1.e-9
            cache[op]=dat
        cache['adj']={k:cache['raw'][k]-cache['sham'][k] for k in cache['raw']}
        for op,dat in cache.items():
            ret.update({p+'_'+op+'_'+k:v for k,v in dat.items()})
    for radius,match in [('expand','h'),('shrink','z')]:
        for p in 'hz':
            # On the other scale apply exactly the same early-layer kernels and their corresponding sham.
            key=p+'_'+radius+'_'
            for method,op in OPERATORS.items():
                label=method+'_7' if p==match else 'other_'+method
                ret[key+op]=row[p+'_'+label]-row[p+'_orig']
            ret[key+'adj']=ret[key+'raw']-ret[key+'sham']
        for k in ('raw','sham','adj'):
            tail='_'+radius+'_'+k
            ret['extra'+tail]=ret['h'+tail]-ret['z'+tail]
    return ret
def verify_endpoints(tag,uid,rec,ts,names,pick):
    ref='early_ref21' if (CK/'early_ref21'/tag).is_dir() else 'kernel20'
    prefix=CK/ref/tag/uid
    old={k['arm']:k for k in json.loads(prefix.with_suffix('.json').read_text())['rows']}
    with np.load(prefix.with_suffix('.npz'),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['pick'],pick)
        keys=f['arms'].tolist()
        scores=f['targets']
        for k,q in [('orig','orig'),('change_7','change_early'),('sham_7','sham_early')]:
            for p in ['h_','z_']:
                np.testing.assert_array_equal(ts[names.index(p+k)],scores[keys.index(p+q)])
                for m in ['D1','D0','cut','n','ring','used_fp','D1_5','D1_30']:assert rec[p+k][m]==old[p+q][m]
    if not len(pick):return None
    prefix=CK/'space20'/tag/uid
    old={k['arm']:k for k in json.loads(prefix.with_suffix('.json').read_text())['rows']}
    with np.load(prefix.with_suffix('.npz'),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['pick'],pick)
        return f['targets'][f['arms'].tolist().index('h_local'),1].astype(np.float64)>old['h_local']['cut']
def group_info(hits,ts,names,pick,rec,cross,obj):
    rows=[];totals=[]
    for scope,ids in [('all',np.arange(ts.shape[-1])),('oriented',pick)]:
        if not len(ids):continue
        H=dict(zip(names,hits[:,1][:,ids]))
        S=dict(zip(names,ts[:,1][:,ids]))
        z=H['z_orig'];h=H['h_orig'];L=z&~h
        line=dict(**obj,scope=scope,n=len(ids))
        raw=dict(**line,lost=int(L.sum()))
        ops={}
        if scope=='oriented':
            donors=cross[ids]
            line['cross_of_L']=mm20(donors[L]);raw['cross']=int(donors[L].sum())
        for method,op in OPERATORS.items():
            s='h_'+method+'_';w='z_'+method+'_'
            full,only,without=H[s+'7'],H[s+'2'],H[s+'5']
            states={'full_saved':full,'only_saved':only,'joint_saved':full&only,'depends3':full&~without,
                    'both3':only&~H[w+'2'],'full_both':full&~H[w+'7'],
                    'E_saved':H[s+'E'],'G_saved':H[s+'G'],'localE_saved':H[s+'localE']}
            if scope=='oriented':
                states.update(full_cross=full&donors,only_cross=only&donors,dep_cross=full&~without&donors,
                              E_cross=H[s+'E']&donors,localE_cross=H[s+'localE']&donors)
            v={}
            for k,a in states.items():
                raw[op+'_'+k]=int(a[L].sum())
                v[k]=mm20(a[L])
            for j,label in [('7','full'),('2','three'),('5','without'),('E','Ess'),('G','green'),('localE','local')]:
                result=paired20(z,h,H[s+j],H[w+j])
                for k in ('on_l','on_m','on_hits','rel_l','both_l','net'):
                    v[label+'_'+k]=result[k]
                score=S[s+j]>rec['h_orig']['cut']
                threshold=S['h_orig']>rec[s+j]['cut']
                v[label+'_score']=.5*(mm20(score)-mm20(h)+mm20(H[s+j])-mm20(threshold))
                v[label+'_cut']=.5*(mm20(threshold)-mm20(h)+mm20(H[s+j])-mm20(score))
                assert abs(v[label+'_score']+v[label+'_cut']-result['net'])<1.e-10
            ops[op]=v
        ops['adj']={k:ops['raw'][k]-ops['sham'][k] for k in ops['raw']}
        for k,v in ops.items():line.update({k+'_'+q:x for q,x in v.items()})
        rows.append(line);totals.append(raw)
    return rows,totals
def summary(tags):
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[];groups=[];counts=[]
    for tag in tags:
        for obj,rec,hits,ts,names,pick in base.archives('route21',tag):
            old=verify_endpoints(tag,obj['uid'],rec,ts,names,pick)
            for m in ['D1','site_D1','D0','site_D0','D1_5','D1_30']:
                if m.startswith('site') and not len(pick):continue
                v={k:r[m] for k,r in rec.items()}
                assert np.isfinite(list(v.values())).all()
                rows.append(dict(**obj,endpoint=m,**effects(v)))
            g,c=group_info(hits,ts,names,pick,rec,old,obj)
            groups+=g;counts+=c
        print('checked unchanged and early treatment endpoints',tag,flush=True)
    mode='avg5' if set(tags)==set(TAGS20) else 'first2' if set(tags)==set(FIRST) else tags[0]
    def collect(tab,level):
        labels=[k for k in tab if k not in (level,'domain','uid','tag','n')]
        parts=[]
        for group,subset in tab.groupby(level):
            keep=[k for k in labels if not (level=='scope' and group=='all' and 'cross' in k)]
            if mode=='avg5':parts.append(aggregate(subset,[level],keep))
            else:parts.append(aggregate20(subset,[level],keep))
        return pd.concat(parts,ignore_index=True)
    a,b,c=map(pd.DataFrame,(rows,groups,counts))
    assert len(a)==len(tags)*(121*4+115*2) and len(c)==len(b)==len(tags)*236
    save20(a,OUT/'effects_by_photo.csv');save20(b,OUT/'by_point_group.csv')
    save20(c,OUT/'counts_by_photo.csv')
    save20(c.groupby(['scope','domain','tag'],as_index=False).sum(numeric_only=True),OUT/'counts.csv')
    res=collect(a,'endpoint');rr=collect(b,'scope')
    save20(res,OUT/'effects_summary.csv');save20(rr,OUT/'point_group_summary.csv')
    for ep in ['D1','site_D1']:
        x=res[res.weight.eq(mode)&res.endpoint.eq(ep)]
        body=line20(x,SHORT)
        (BASE/('route21_'+ep+'.txt')).write_text(ep+'\n'+body,encoding='utf8')
    print('PASS route summaries',mode,len(res),len(rr))
if __name__=='__main__':summary(sys.argv[1:] or TAGS20)
