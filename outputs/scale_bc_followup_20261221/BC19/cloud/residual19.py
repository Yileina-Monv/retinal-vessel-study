"""Follow-up contrasts within E3. Green response, residual state, channel mean and spatial changes."""
from green19 import *
def build(tag,r,ls,audit):
    uid=r['uid']
    x=norm(rgb(uid))
    d=next(edits(x,ls,r['scale_px']))[1:2]
    # Only the input green plane is modified, using exactly the previous oriented edit.
    halo=(SIDE-CORE)//2
    padded=F.pad(d,(halo,halo+CORE,halo,halo+CORE))
    audit.update(active=0,inactive=0,inverse_checked=0,applied=0.,post_error=0.,worst=0.,shift=0.,dc=0.,total=0.)
    def generate(m,t,verify,groups):
        assert len(groups)==len(t)==1 and t.shape[-1]==SIDE
        y,x=groups[0]*CORE
        delta=torch.zeros_like(t)
        delta[:,1:2]=padded[:,y:y+SIDE,x:x+SIDE]
        active=bool(torch.any(delta!=0))
        audit['active' if active else 'inactive']+=1
        reference={};response={};pred={}
        for key in ['z','h']:
            s=STEPS[key]
            a=encode(m,up(t,s))
            pred[key]=replace(m,a,a['E3'])
            yield key+'_orig',pred[key]
            if active:
                e=encode(m,up(t-delta,s))
                response[key]=a['E3'].float()-e['E3'].float()
            reference[key]=a
        doverify=active and not audit['inverse_checked']
        entire=offsets(reference['z']['E3'],reference['h']['E3'],doverify)
        if active:
            sig=offsets(response['z'],response['h'],doverify)
            audit['inverse_checked']=1
        for key in ['z','h']:
            a=reference[key]
            f=a['E3']
            def give(delta):
                return (f.float()+delta).clamp_min(0).to(f.dtype)
            with torch.autocast('cuda',enabled=False):
                dg=sig[key] if active else torch.zeros_like(entire[key])
                de=entire[key]-dg
                mu=de.mean((2,3),keepdim=True)
                spatial=de-mu
                shifted=spatial.roll((spatial.shape[-1]//2,)*2,(-2,-1))
                a1=give(spatial).float()-f.float()
                a2=give(shifted).float()-f.float()
                n1=torch.linalg.vector_norm(a1);n2=torch.linalg.vector_norm(a2)
                n=torch.minimum(n1,n2)
                aligned=give(a1*(n/n1.clamp_min(1e-9)))
                wrong=give(a2*(n/n2.clamp_min(1e-9)))
                u=torch.linalg.vector_norm(aligned.float()-f.float())
                v=torch.linalg.vector_norm(wrong.float()-f.float())
                audit['post_error']+=float((u-v).abs());audit['applied']+=float(n)
                audit['worst']=max(audit['worst'],float((u-v).abs()/n.clamp_min(1e-9)))
                audit['dc']+=float(mu.square().sum()*f.shape[-1]**2)
                audit['total']+=float(de.square().sum())
                audit['shift']+=float(spatial.square().sum())
                if verify:
                    torch.testing.assert_close(spatial+mu+dg,entire[key],atol=5e-6,rtol=1e-5)
                    torch.testing.assert_close(shifted.square().sum(),spatial.square().sum(),atol=1e-5,rtol=1e-5)
            yield key+'_g',replace(m,a,give(dg)) if active else pred[key]
            full=replace(m,a,give(entire[key]))
            yield key+'_all',full
            yield key+'_e',replace(m,a,give(de)) if active else full
            yield key+'_dc',replace(m,a,give(mu))
            yield key+'_space',replace(m,a,give(spatial))
            yield key+'_aligned',replace(m,a,aligned)
            yield key+'_shifted',replace(m,a,wrong)
    return SIDE,generate,True
def cross(tag,d):
    rows=[]
    for uid,g in d.groupby('uid'):
        u=g.set_index('arm')
        with np.load(ARCH/'residual'/tag/(uid+'.npz')) as z:
            peak=dict(zip(z['arms'],z['targets'][:,1]))
            pick=z['pick']
        for m,direction in [('h','rescue'),('z','suppress')]:
            a=m+'_orig';b=m+'_e'
            if m=='z':a,b=b,a
            rate0=lambda k,l:np.mean(peak[k][pick]>float(u.at[l,'cut']))
            p,q,r,s=[rate0(j,k) for j,k in [(a,a),(a,b),(b,a),(b,b)]]
            assert abs(p-u.at[a,'site_D1'])<1e-10 and abs(s-u.at[b,'site_D1'])<1e-10
            xx=.5*(r-p+s-q);yy=.5*(q-p+s-r)
            assert abs(xx+yy-(s-p))<1e-9
            rows.append(dict(uid=uid,tag=tag,domain=g.domain.iloc[0],direction=direction,
                             target=xx,cut=yy,total=s-p,target_first=r-p,cut_first=q-p))
    return pd.DataFrame(rows)
def summarize():
    from summary19 import raw,wide,publish,dump,VALS,CATS
    d=pd.concat([raw('residual',tag) for tag in TAGS],ignore_index=True)
    out=[];photo=[]
    for met in VALS:
        t=wide(d,met)
        v=t.to_dict('series')
        for label,k,sign in [('rescue','h',1.),('suppress','z',-1.)]:
            def diff(x):return sign*(t[k+'_'+x]-t[k+'_orig'])
            u={x:diff(x) for x in ['g','e','all','dc','space','aligned','shifted']}
            u['g_last']=u['all']-u['e']
            u['e_last']=u['all']-u['g']
            u['g_average']=.5*(u['g']+u['g_last'])
            u['e_average']=.5*(u['e']+u['e_last'])
            u['e_minus_g']=u['e_average']-u['g_average']
            u['eg_interaction']=u['all']-u['g']-u['e']
            u['space_average']=.5*(u['space']+u['e']-u['dc'])
            u['dc_average']=.5*(u['dc']+u['e']-u['space'])
            u['space_minus_dc']=u['space_average']-u['dc_average']
            u['alignment']=u['aligned']-u['shifted']
            for a,b,c in [('space_average','dc_average','e'),('g_average','e_average','all')]:
                np.testing.assert_allclose(u[a]+u[b],u[c],atol=1.e-8)
            v.update({label+'_'+j:z for j,z in u.items()})
        publish(out,'residual',met,v,photo if met=='site_D1' else None)
    pairs=pd.concat([cross(tag,d[d.tag==tag]) for tag in TAGS],ignore_index=True)
    write(pairs,RAW/'residual_cross.csv')
    for dr,u in pairs.groupby('direction'):
        v=u.set_index(CATS).drop(columns=['direction'])
        publish(out,'residual','site_cross',{dr+'_'+k:v[k] for k in v})
    dump('residual',out,photo,['site_D1'],['rescue_e','suppress_e','rescue_g','suppress_g','rescue_alignment','suppress_alignment'])
def main(smoke=False):
    for tag in TAGS:
        d=execute(tag,'residual',build,16,only_oriented=True,store_points=True,smoke=smoke)
        if smoke:continue
        first=d[d.arm.str.endswith(('_orig','_all'))].copy()
        first['arm']=first.arm.str.replace('_all','_whole',regex=False)
        a=getdata('positive',tag)
        b=a[a.arm.isin(first.arm)]
        v=first.merge(b,on=['tag','uid','domain','arm'],suffixes=('','_old'),validate='1:1')
        assert len(v)==len(first)==460
        for k in ['D1','D0','site_D1','site_D0','cut','peak_z']:
            np.testing.assert_allclose(v[k],v[k+'_old'],atol=1e-8,rtol=0)
        q=getdata('residual_quality',tag)
        assert (q.inverse_checked==1).all()
        np.testing.assert_allclose(q.dc+q['shift'],q.total,rtol=1.e-5)
        save_audit('residual_'+tag,rows_matched=len(v),matched=True,
                    energy_fraction_dc=q.dc.sum()/q.total.sum(),
                    average_post_match_error=q.post_error.sum()/q.applied.sum(),
                    worst_post_match_error=q.worst.max())
    if not smoke:summarize()
    print(stamp(),'END RESIDUAL',flush=True)
if __name__=='__main__':main('--smoke' in sys.argv)