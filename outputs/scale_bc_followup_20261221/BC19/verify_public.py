"""Standard-library audit of aggregate results. This script performs no model inference."""
from pathlib import Path
import sys,csv,json,math,hashlib
BASE=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
def read(name):
    with (BASE/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def near(a,b,tol=2e-6):
    if not math.isclose(a,b,abs_tol=tol,rel_tol=1e-7):raise AssertionError((a,b))
def verify():
    assert __debug__
    rows=read('results.csv')
    index={}
    for r in rows:
        key=tuple(r[x] for x in ('analysis','tag','domain','series','metric'))
        assert key not in index,key
        assert r['domain'] in ['MAPLES','IDRiD'] and int(r['images'])>=10
        assert sum(int(r[k]) for k in ['pos','tie','neg'])==int(r['images']),key
        assert all(math.isfinite(float(r[k])) for k in ['mean','median','lo','hi','loo_min','loo_max'])
        assert float(r['lo'])<=float(r['hi']) and float(r['loo_min'])-1e-5<=float(r['mean'])<=float(r['loo_max'])+1e-5
        index[key]=r
    tags=['I27','M27','I28','I29','M28']
    for k,r in index.items():
        a,t,d,s,m=k
        if t.startswith('avg'):
            included=tags[2:] if t=='avg3' else tags[:int(t[3:])]
            q=[index[a,b,d,s,m] for b in included]
            assert {z['images'] for z in q}=={r['images']}
            near(float(r['mean']),sum(float(z['mean']) for z in q)/len(q))
        if a in ['paths','channel','h2','scales','green19','phase','positive','residual','replication'] and s!='D1_min5':
            n=(72 if d=='IDRiD' else 43) if a in ('green19','positive','residual','replication') or s.startswith('site_') else (74 if d=='IDRiD' else 47)
            assert int(r['images'])==n,k
    for d in ('IDRiD','MAPLES'):
        for t in tags+['avg5']:
            def get(a,s,m):
                return float(index[a,t,d,s,m]['mean'])
            for s in ['D1','D0','site_D1','site_D0','D1_5','D1_30']:
                for mode in ['rescue','suppress']:
                    def ex(k):return get('replication',s,mode+'_'+k)
                    near(ex('aligned')-ex('shifted'),ex('alignment'))
                    if t in tags[:2]:
                        for name in ['all','e','g','space','dc','aligned','shifted','alignment']:
                            near(ex(name),get('residual',s,mode+'_'+name))
            for s in ['D1','site_D1','D0','D1_5','D1_30','fixed_D1','D1_min5','margin']:
                def m(k):return get('scales',s,k)
                near(m('z')-m('n'),m('nz'));near(m('h')-m('z'),m('zh'));near(m('nz')+m('zh'),m('nh'))
                def p(k):return get('h2',s,k)
                near(p('D1')-p('D0'),p('dense'));near(p('S1')-p('S0'),p('sparse'));near(p('dense')-p('sparse'),p('gap'))
            for s,source in [('D1_cross','D1'),('site_cross','site_D1')]:
                for step in ['nz','zh']:
                    def v(k):return get('scales',s,step+'_'+k)
                    near(v('net'),get('scales',source,step))
                    near(v('net'),v('won')-v('lost'));near(v('net'),v('target')+v('cut'))
                    near(v('both')+v('won')+v('lost')+v('neither'),100)
        for t in ['I27','M27','avg2']:
            for s in ['D1','D0','site_D1','D1_5','D1_30','fixed_D1','margin']:
                def g(k):return get('green19',s,k)
                def r(k):return get('paths',s,k)
                def c(k):return get('channel',s,k)
                for step in ['nz','zh']:
                    a,b=step
                    near(g(step+'_withdraw'),g(step+'_orig')-g(step+'_remove'))
                    near(g(step+'_reinstate'),g(step+'_only')-g(step+'_erase'))
                    near(g(step+'_withdraw'),g(b+'_effect_out')-g(a+'_effect_out'))
                def pos(k):return get('positive',s,k)
                def res(k):return get('residual',s,k)
                for kind in ['rescue','suppress']:
                    def x(n):return res(kind+'_'+n)
                    near(x('all'),pos(kind+'_whole'))
                    near(x('all'),x('e_average')+x('g_average'))
                    near(x('e'),x('dc_average')+x('space_average'))
                    near(x('aligned')-x('shifted'),x('alignment'))
                    if s=='site_D1':
                        def u(n):return get('residual','site_cross',kind+'_'+n)
                        near(u('total'),x('e'));near(u('target')+u('cut'),x('e'))
                for k in ['z_orig','h_orig']:near(pos(k),g(k))
                for mode in ['rescue','suppress','both']:
                    near(pos(mode+'_specific'),pos(mode+'_response')-pos(mode+'_permuted'))
                    near(g(mode+'_specific'),g(mode+'_response')-g(mode+'_permuted'))
                    near(c(mode+'_specific'),c(mode+'_target')-c(mode+'_control'))
                def phase(k):return get('phase',s,k)
                near(phase('gap_total'),r('gap'))
                near(phase('gap_phase')+phase('gap_route'),phase('gap_actual'))
                near(phase('gap_tied')+phase('gap_removed'),phase('gap_actual'))
                for context in ['S','D']:
                    for switch in [0,1]:
                        def u(k):return phase(context+str(switch)+'_'+k)
                        near(u('Y22'),r(context+str(3*switch+4)))
                        near(u('Y33'),r(context+str(3*switch)))
                        near(u('Y22')-u('Y33'),u('actual'))
                        near(u('route_first'),u('Y23')-u('Y33'))
                        near(u('phase_first'),u('Y32')-u('Y33'))
                        near(u('Y2m')-u('Y3m'),u('tied'))
                        near(u('phase')+u('route'),u('actual'))
                near(c('gap'),r('gap'))
                near(c('gap'),c('D_orig')-c('S_orig'))
                if t!='avg2':
                    near(c('gap'),get('h2',s,'gap'))
                    if s=='site_D1':
                        for step in ['nz','zh']:near(g(step+'_orig'),get('scales',s,step))
                for k in ('S','D'):
                    near(r(k+'7')-r(k+'0'),r(k+'_net'))
                    near(sum(r(k+'_'+a) for a in ['E3','B','U2']),r(k+'_net'))
                    for j,path in enumerate(['E3','B','U2']):
                        bit=1<<j
                        near(r(k+'_'+path+'_only'),r(k+str(bit))-r(k+'0'))
                        near(r(k+'_'+path+'_last'),r(k+'7')-r(k+str(7-bit)))
                        # Independent check using subset coefficients instead of enumerating orders.
                        sh=sum((r(k+str(i+bit))-r(k+str(i)))*(1/3 if i in (0,7-bit) else 1/6)
                               for i in range(8) if not i&bit)
                        near(sh,r(k+'_'+path))
                for path in ['E3','B','U2']:near(r('gap_'+path),r('D_'+path)-r('S_'+path))
                near(r('gap'),sum(r('gap_'+m) for m in ['E3','B','U2']))
                for group in ['all','target','control']:
                    near(c('rescue_'+group),c('S_'+group)-c('S_orig'))
                    near(c('suppress_'+group),c('D_orig')-c('D_'+group))
                    near(c('after_'+group),c('gap')-2*c('both_'+group))
                    for k in ['S','D']:near(c(k+'_'+group),c(k+group+'1')-c(k+group+'0'))
    for t in tags[:2]:
        channels=read('channels_'+t+'.csv')
        for dom in ['IDRiD','MAPLES']:
            part=[z for z in channels if z['evaluation']==dom]
            assert len(part)==256 and {int(z['channel']) for z in part}==set(range(256))
            assert all(z['discovery']!=z['evaluation'] and z['tag']==t for z in part)
            for name in ['target','control']:
                assert sorted(int(z['pair']) for z in part if z['set']==name)==list(range(32))
            ordered=sorted(part,key=lambda z:(-float(z['score']),int(z['channel'])))
            assert all(z['set']=='target' for z in ordered[:32])
    print('PASS',len(index),'group estimates. Repeated measures, endpoints, decomposition and cross-source panels verified.')
if __name__=='__main__':verify()