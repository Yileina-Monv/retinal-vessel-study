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
                 negative=0,elements=0)
    def generate(m,t,verify,groups):
        assert len(groups)==len(t)==1 and t.shape[-1]==SIDE
        y,x=groups[0]*CORE
        delta=torch.zeros_like(t)
        delta[:,1:2]=padded[:,y:y+SIDE,x:x+SIDE]
        active=bool(torch.any(delta!=0))
        audit['active' if active else 'inactive']+=1
        reference={};response={};pred={}
        for key,s in STEPS.items():
            src=up(t,s)
            a=encode(m,src)
            orig=tail(m,a,'B')
            if verify:assert torch.equal(orig,m(src))
            pred[key]=back(orig,SIDE)
            yield key+'_orig',pred[key]
            if active:
                e=encode(m,up(t-delta,s))
                yield key+'_erase',back(tail(m,e,'B'),SIDE)
                yield key+'_remove',replace(m,a,e['E3'])
                yield key+'_only',replace(m,e,a['E3'])
                response[key]=a['E3'].float()-e['E3'].float()
            else:
                for name in ['erase','remove','only']:yield key+'_'+name,pred[key]
            if key!='n':reference[key]=a
        doverify=active and not audit['inverse_checked']
        entire=offsets(reference['z']['E3'],reference['h']['E3'],doverify)
        if active:
            sig=offsets(response['z'],response['h'],doverify)
            audit['inverse_checked']=1
        for key in ['z','h']:
            a=reference[key]
            f=a['E3']
            if active:
                loc=sig[key];wrong=loc.roll(shifts=f.shape[1]//2,dims=1)
                # Swap sign and size are fixed by the two donors. Only the channel assignment differs.
                with torch.autocast('cuda',enabled=False):
                    ww=(f.float()+loc).to(f.dtype)
                    vv=(f.float()+wrong).to(f.dtype)
                    audit['negative']+=int((ww<0).sum())
                    audit['elements']+=ww.numel()
                    en=loc.square().sum()
                    audit['shift_energy']+=float(en)
                    assert torch.allclose(en,wrong.square().sum(),atol=1e-6,rtol=1e-5)
                    m1=torch.linalg.vector_norm(ww.float()-f.float())
                    m2=torch.linalg.vector_norm(vv.float()-f.float())
                    audit['rel_perm_error']=max(audit['rel_perm_error'],float((m1-m2).abs()/m1.clamp_min(1e-9)))
                yield key+'_response',replace(m,a,ww)
                yield key+'_permuted',replace(m,a,vv)
            else:
                for name in ['response','permuted']:yield key+'_'+name,pred[key]
            yield key+'_whole',replace(m,a,(f.float()+entire[key]).to(f.dtype))
    return SIDE,generate,True
def main(smoke=False):
    for tag in TAGS:
        t=execute(tag,'green19',build,18,only_oriented=True,smoke=smoke,store_points=True)
        if not smoke:
            a=t[t.arm.str.endswith('_orig')].copy()
            a['arm']=a.arm.str[0]
            b=getdata('scales',tag)
            b=b[b.uid.isin(a.uid)]
            compare(a,b,'green19_anchor_'+tag)
            audit=getdata('green19_quality',tag)
            assert (audit.inverse_checked==1).all()
            save_audit('green19_transfer_'+tag,photos=len(audit),active_windows=int(audit.active.sum()),
                       inactive_windows=int(audit.inactive.sum()),post_cast_max_rms_error=audit.rel_perm_error.max(),
                       fraction_negative=audit.negative.sum()/audit.elements.sum())
    print(stamp(),'END GREEN19',flush=True)
if __name__=='__main__':main('--smoke' in sys.argv)
