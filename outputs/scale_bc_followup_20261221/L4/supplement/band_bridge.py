"""Post-hoc link between two separate results. Preserve all non-E3 green contexts.
Recompute all original endpoints on the L4. No attribution from cohort aggregates.
"""
from support import *
from paired import SIDE,CORE,HALO,evaluate,tail,read as readout
from bands import KEYS,encode,matrices
from signal_test import edits
from real import sites
from common import logit
OTHERS=[j for j in range(32) if not (j&8)]
def split(z,check):
    with torch.autocast('cuda',enabled=False):
        m=z.shape[-1];n=2*m//3
        u,d=matrices(n,m,z.device)
        a=z.float()
        low=u@((d@(a@d.T))@u.T)
        high=a-low
        if check:
            leakage=(d@(high@d.T)).abs().max().item()
            ratio=(low*high).sum().abs()/a.square().sum().clamp_min(1e-12)
            assert leakage<2e-4 and ratio<2e-5,(leakage,float(ratio))
            torch.testing.assert_close(low+high,a,atol=2e-5,rtol=1e-6)
        return low,high
def signals(m,original,erased,lo,hi,active):
    if not active:
        v=readout(tail(m,original,'B'))
        for key in ['s','l','h']:
            for code in (range(32) if key=='s' else OTHERS):yield key+str(code),v
        return
    # All 16 contexts for the other four pathways; the E3 step is off / full / low / high.
    for code in OTHERS:
        f={key:(original if code&(1<<i) else erased)[key] for i,key in enumerate(KEYS)}
        for k,z in [('s'+str(code),erased['E3']),('s'+str(code+8),original['E3']),('l'+str(code),lo),('h'+str(code),hi)]:
            yield k,readout(tail(m,{**f,'E3':z},'B'))
def variants(delta):
    def generate(m,t,verify,groups):
        assert len(groups)==1
        orig=encode(m,up(t,1.5))
        # Actual full feature bands: 0 is the joint lowpass; 31 is intact.
        smooth={k:split(v,verify)[0].to(v.dtype) for k,v in orig.items()}
        for mask in range(32):
            mixture={k:(orig if mask&(1<<i) else smooth)[k] for i,k in enumerate(KEYS)}
            yield 'b'+str(mask),readout(tail(m,mixture,'B'))
        if delta is None:return
        iy,ix=groups[0]
        y=iy*CORE-HALO;u=ix*CORE-HALO
        h,w=delta.shape[-2:]
        y0,y1=max(y,0),min(y+SIDE,h)
        x0,x1=max(u,0),min(u+SIDE,w)
        d=torch.zeros_like(t)
        d[:,1,y0-y:y1-y,x0-u:x1-u]=delta[1,y0:y1,x0:x1]
        if not bool(d.any()):
            yield from signals(m,orig,None,None,None,False)
            return
        erased=encode(m,up(t-d,1.5))
        e=erased['E3'];a=orig['E3']
        low,high=split(a.float()-e.float(),True)
        lo=(e.float()+low).to(e.dtype);hi=(e.float()+high).to(e.dtype)
        yield from signals(m,orig,erased,lo,hi,True)
    return generate
@torch.inference_mode()
def run(tag):
    m=model(tag);chosen=sites('near');begin=time.monotonic();obs=[]
    for j,r in enumerate(ROSTER,1):
        uid=r['uid'];ps=chosen.get(uid,[])
        p=CACHE/'bridge'/tag/(uid+'.json')
        part=fresh_log(p)
        if part is None:
            ref=Ref(r);pos={tuple(pt):ix for ix,pt in enumerate(ref.pos)}
            pick=np.asarray([pos[(v['y'],v['x'])] for v in ps],dtype=int)
            delta=next(edits(norm(rgb(uid)),ps,r['scale_px'])) if ps else None
            got,w=evaluate(m,tag,r,'bridge',j<=2,(SIDE,variants(delta),True))
            original=next(t['cut'] for t in got if t['arm']=='b31')
            part=[]
            for d,(center,peak) in zip(got,w['targets']):
                rec={k:d[k] for k in ['uid','tag','domain','arm','n','D0','D1','cut','used_fp','ring','auc','D1_5','D1_30']}
                rec.update(sites=len(pick),site_D1=rate(peak[pick]>d['cut']),site_D0=rate(center[pick]>d['cut']),
                           unchanged_cut_D1=rate(peak[pick]>original),all_fixed_cut=rate(peak>original))
                part.append(rec)
            cache_rows(p,part)
        assert len(part)==(96 if ps else 32) and all(z['uid']==uid for z in part)
        obs+=part
        if j in (1,3,121) or j%10==0:status(begin,j,len(ROSTER),'bridge',tag)
    write(pd.DataFrame(obs),RAW/('bridge_'+tag+'.csv'))
def stats():
    details=[];summary=[];checks=[]
    for tag in TAGS:
        a=csvread(RAW/f'bridge_{tag}.csv')
        assert len(a)==121*32+115*64 and not a.duplicated(['uid','arm']).any()
        testscores(a)
        e3=read('signal_paths_'+tag)
        b=read('bands_'+tag)
        k={31:'z_base',0:'all_common',21:'E13_common',**{31-(1<<i):key+'_common' for i,key in enumerate(KEYS)}}
        mapping={'b'+str(m):v for m,v in k.items()}
        cb=a[a.arm.isin(mapping)].copy()
        cb['arm']=cb.arm.map(mapping)
        ck=cb.merge(b,on=['uid','arm','tag','domain'],validate='1:1',suffixes=('_a','_b'))
        assert len(ck)==121*8
        sg=a[a.arm.str.startswith('s')].copy()
        sg['arm']='z_'+sg.arm.str[1:]
        sk=sg.merge(e3,on=['uid','arm','tag','domain'],validate='1:1',suffixes=('_a','_b'))
        assert len(sk)==115*32
        for f,metrics in [(ck,['D1','D0','cut']),(sk,['D1','D0','cut','site_D1','site_D0','unchanged_cut_D1'])]:
            for name in metrics:np.testing.assert_allclose(f[name+'_a'],f[name+'_b'],atol=1e-9,rtol=0)
        checks.append(dict(tag=tag,full_band_controls=len(ck),green_controls=len(sk),images=121))
        for ds,g in a.groupby('domain'):
            for measure in ['D1','D0','D1_5','D1_30','all_fixed_cut']:
                v=g[g.arm.str.startswith('b')].pivot(index='uid',columns='arm',values=measure)
                v=v[['b'+str(j) for j in range(32)]]
                z=decomp(v,[1,2,4,8,16],KEYS)
                def add(k,t):row(summary,tag,ds,'bands_'+measure,k,t)
                add('total',v.b31-v.b0)
                for name in KEYS:add(name,z[name])
                add('remaining_four',z[['E0','E1','E2','B']].sum(1))
                add('only_E3',v.b8-v.b0);add('remove_E3',v.b31-v.b23)
                if measure=='D1':
                    details.append(z.assign(tag=tag,domain=ds,question='frequency',total=v.b31-v.b0).reset_index())
            for measure in ['site_D1','site_D0','D1','unchanged_cut_D1']:
                p=g[g.sites>0].pivot(index='uid',columns='arm',values=measure)
                df=e3[e3.domain==ds].pivot(index='uid',columns=['scale','edit'],values=measure)
                assert p.index.equals(df.index) and not p.isna().any().any()
                terms=[]
                for code in OTHERS:
                    weight=1/(5*math.comb(4,code.bit_count()))
                    a0=p['s'+str(code)];a1=p['s'+str(code+8)]
                    l=p['l'+str(code)];h=p['h'+str(code)]
                    native=df.n[code+8]-df.n[code]
                    terms.append(weight*pd.DataFrame(dict(original_grid=native,zoom=a1-a0,
                                low_zoom=.5*(l-a0+a1-h),extra=.5*(h-a0+a1-l),high_first=h-a0,
                                high_last=a1-l,interaction=a1-l-h+a0)))
                result=sum(terms)
                result['common_delta']=result.low_zoom-result.original_grid
                result['E3_delta']=result.zoom-result.original_grid
                z=decomp((df.z-df.n).reindex(columns=range(32)),[1,2,4,8,16],KEYS)
                np.testing.assert_allclose(result.E3_delta,z.E3,atol=1e-9)
                np.testing.assert_allclose(result.extra+result.common_delta,z.E3,atol=1e-9)
                for key in result:row(summary,tag,ds,'green_'+measure,key,result[key])
                row(summary,tag,ds,'green_'+measure,'extra_minus_common',result.extra-result.common_delta)
                if measure=='site_D1':
                    details.append(result.assign(tag=tag,domain=ds,question='green').reset_index())
    write(pd.concat(details,ignore_index=True),RAW/'bridge_images.csv')
    combined('bridge',[pd.DataFrame(summary)],['green_site_D1','bands_D1'],['E3','remaining_four','extra','common_delta','E3_delta'])
    save_audit('bridge',checks=checks,frequencies=32,green_contexts=16,exploratory=True)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    if '--summary' not in sys.argv:
        for t in TAGS:run(t)
    stats()
