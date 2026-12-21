"""Three registered scales. Shift green evidence on one skip with B held at the recipient state."""
from bench import *
from signal_test import edits
from bands import encode,matrices
from paired import tail,CORE
import argparse

def replace(m,a,w):
    return back(tail(m,{**a,'E3':w},'B'),SIDE)

def offsets(small,big,check=False):
    # Work on matching physical positions. Preserve the complement on the larger grid.
    with torch.autocast('cuda',enabled=False):
        u,d=matrices(small.shape[-1],big.shape[-1],small.device)
        project=lambda m,t:m@(t@m.T)
        w=project(d,big.float())-small.float()
        rev=-project(u,w)
        if check:
            assert float((project(d,rev)+w).abs().max())<2e-4
            assert float((project(d,big.float()+rev)-small.float()).abs().max())<2e-4
        return {'z':w,'h':rev}

def build(tag,r,ls,audit):
    uid=r['uid']
    x=norm(rgb(uid))
    d=next(edits(x,ls,r['scale_px']))[1:2]
    # Only the input green plane is modified, using exactly the previous oriented edit.
    halo=(SIDE-CORE)//2
    padded=F.pad(d,(halo,halo+CORE,halo,halo+CORE))
    audit.update(active=0,inactive=0,inverse_checked=0,shift_energy=0.,rel_perm_error=0.,
                 negative=0,elements=0,negative_energy=0.,matched_energy=0.,post_error=0.,applied=0.)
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
            if active:
                with torch.autocast('cuda',enabled=False):
                    loc=sig[key]
                    wrong=loc.roll(shifts=f.shape[1]//2,dims=1)
                    x=f.float()
                    raw=x+loc
                    a1=raw.clamp_min(0)-x
                    a2=(x+wrong).clamp_min(0)-x
                    n1=torch.linalg.vector_norm(a1);n2=torch.linalg.vector_norm(a2)
                    n=torch.minimum(n1,n2)
                    ww=(x+a1*(n/n1.clamp_min(1e-9))).clamp_min(0).to(f.dtype)
                    vv=(x+a2*(n/n2.clamp_min(1e-9))).clamp_min(0).to(f.dtype)
                    u=torch.linalg.vector_norm(ww.float()-x)
                    v=torch.linalg.vector_norm(vv.float()-x)
                    assert ww.amin()>=0 and vv.amin()>=0
                    audit['shift_energy']+=float(loc.square().sum())
                    audit['negative_energy']+=float(raw.clamp_max(0).square().sum())
                    audit['matched_energy']+=float(u**2)
                    audit['negative']+=int((raw<0).sum())
                    audit['elements']+=raw.numel()
                    audit['rel_perm_error']=max(audit['rel_perm_error'],float((u-v).abs()/n.clamp_min(1e-9)))
                    audit['post_error']+=float((u-v).abs());audit['applied']+=float(n)
                yield key+'_response',replace(m,a,ww)
                yield key+'_permuted',replace(m,a,vv)
            else:
                for name in ['response','permuted']:yield key+'_'+name,pred[key]
            yield key+'_whole',replace(m,a,(f.float()+entire[key]).clamp_min(0).to(f.dtype))
    return SIDE,generate,True
def summarize():
    from summary19 import raw,wide,publish,dump,VALS
    out=[];photo=[]
    e=pd.concat([raw('positive',tag) for tag in TAGS],ignore_index=True)
    r=pd.concat([raw('green19',tag) for tag in TAGS],ignore_index=True)
    for name in VALS:
        q=wide(e,name)
        z=wide(r,name)
        v=q.to_dict('series')
        for arm in ['response','permuted','whole']:
            v['rescue_'+arm]=q['h_'+arm]-q.h_orig
            v['suppress_'+arm]=q.z_orig-q['z_'+arm]
            v['both_'+arm]=.5*(v['rescue_'+arm]+v['suppress_'+arm])
        for s in ['rescue','suppress','both']:
            v[s+'_specific']=v[s+'_response']-v[s+'_permuted']
        v['rescue_change']=v['rescue_response']-(z.h_response-z.h_orig)
        v['suppress_change']=v['suppress_response']-(z.z_orig-z.z_response)
        publish(out,'positive',name,v,photo if name=='site_D1' else None)
    dump('positive',out,photo,['site_D1'],['rescue_response','suppress_response','rescue_specific','suppress_specific'])
def main():
    for tag in TAGS:
        d=execute(tag,'positive',build,8,only_oriented=True,store_points=True)
        a=d[d.arm.str.endswith('_orig')].copy();a['arm']=a.arm.str[0]
        b=getdata('scales',tag);b=b[b.uid.isin(a.uid)&b.arm.isin(['z','h'])]
        c=a.merge(b,on=['uid','arm','domain','tag'],validate='1:1',suffixes=('','_old'))
        assert len(c)==len(b)==len(a)==230
        for k in ['D1','D0','site_D1','site_D0','cut','peak_z']:
            np.testing.assert_allclose(c[k],c[k+'_old'],atol=1e-8,rtol=0)
        save_audit('positive_anchor_'+tag,rows=len(c),match=True)
        info=getdata('positive_quality',tag)
        assert (info.inverse_checked==1).all()
        save_audit('positive_transfer_'+tag,photos=len(info),
                   negative_fraction=info.negative.sum()/info.elements.sum(),
                   removed_negative_energy_fraction=info.negative_energy.sum()/info.shift_energy.sum(),
                   matched_energy_fraction=info.matched_energy.sum()/info.shift_energy.sum(),
                   final_rms_discrepancy=info.post_error.sum()/info.applied.sum(),
                   worst_relative=info.rel_perm_error.max())
    summarize()
    print(stamp(),'END POSITIVE',flush=True)
if __name__=='__main__':main()