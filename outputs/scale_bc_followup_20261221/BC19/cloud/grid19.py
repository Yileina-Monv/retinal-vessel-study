"""Complete three-path factorial and equal-energy, cross-source E3 channel interventions."""
from h2lib import *
from phase19 import phase_variants
import argparse
from functools import lru_cache

@lru_cache(maxsize=4)
def freeze(tag):
    f=META/'panels'/f'{tag}.json'
    audit=json.loads((SUM/f'panel_{tag}_audit.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==audit['panel_sha256']
    v=json.loads(f.read_text())
    for dom,entry in v.items():
        assert entry['discovery']==crossfit(dom)
        a,b=entry['target'],entry['control']
        assert len(a)==len(b)==32 and len(set(a+b))==64 and min(a+b)>=0 and max(a+b)<256
    return v

def match(states,group,b,audit):
    # Same paired delta for both directions. D→S and S→D have equal norm.
    s=e3(states,'S',b);d=e3(states,'D',b)
    names=['target','control']
    with torch.autocast('cuda',enabled=False):
        diff={name:d[:,group[name]].float()-s[:,group[name]].float() for name in names}
        size=torch.stack([torch.linalg.vector_norm(diff[name]) for name in names])
        desired=size.amin()
        coeff=desired/size.clamp_min(1e-12)
        delta={name:diff[name]*weight for name,weight in zip(names,coeff)}
        numbers=[size[0],size[1],desired,coeff[0],coeff[1]]
        packed={}
        for k,v,sgn in [('S',s,1),('D',d,-1)]:
            lengths=[]
            for name in names:
                idx=group[name]
                a=v[:,idx].float()
                f=(a+sgn*delta[name]).to(v.dtype)
                packed[k,name]=f
                lengths.append(torch.linalg.vector_norm(f.float()-a))
            numbers.extend(lengths)
        n=torch.stack(numbers).cpu().numpy().astype(float)
    assert np.isfinite(n).all() and n[2]>=0 and max(n[3:5])<=1.000001
    audit['matches']+=1
    audit['zero']+=int(n[2]==0)
    audit['target_size']+=n[0];audit['control_size']+=n[1];audit['applied']+=n[2]
    audit['target_fraction']+=n[3];audit['control_fraction']+=n[4]
    for a,c in [n[5:7],n[7:9]]:
        err=abs(a-c)/max(n[2],1.e-9)
        audit['max_rel_error']=max(audit['max_rel_error'],err)
        audit['post_error']+=abs(a-c)
    return packed
def factory(full,smoke=False):
    def build(tag,r,ls,audit):
        if full:
            panel=freeze(tag)[r['domain']]
            group={k:torch.tensor(panel[k],device='cuda',dtype=torch.long) for k in ('target','control')}
            audit.update(discovery=panel['discovery'],zero=0,matches=0,applied=0.,target_size=0.,control_size=0.,
                    target_fraction=0.,control_fraction=0.,post_error=0.,max_rel_error=0.)
        def predict(m,t,check):
            states=paths(m,t,check)
            for k in ('S','D'):
                for code in (range(8) if full else [0,7]):
                    a=code&1;b=(code>>1)&1;u=(code>>2)&1
                    feat=e3(states,k,a)
                    raw=change(m,states[k,b],k,u,feat)
                    if check and code in (0,7):
                        p=PITCH[k]
                        direct=run_grid(m,up(t,3.),p,p,p,details={'H2':STEP[u]})
                        assert torch.equal(raw,direct)
                    yield k+str(code),back(raw,SIDE)
            if not full:return
            for b in (0,1):
                out=match(states,group,b,audit)
                for k in ('S','D'):
                    original=e3(states,k,b);alternate=e3(states,OTHER[k],b)
                    state=states[k,b]
                    yield k+'all'+str(b),back(change(m,state,k,b,alternate),SIDE)
                    for mode in ('target','control'):
                        f=original.clone()
                        f[:,group[mode]]=out[k,mode]
                        if check:
                            mask=torch.ones(256,device='cuda',dtype=torch.bool);mask[group[mode]]=False
                            assert torch.equal(f[:,mask],original[:,mask]) and f.amin()>=0
                        yield k+mode+str(b),back(change(m,state,k,b,f),SIDE)
            yield from phase_variants(m,states,check)
        return SIDE,predict
    return build
def anchors(tag,data):
    a=data[data.arm.isin(['S0','S7','D0','D7'])]
    other=csvread(OLD/'pitch'/f'pitch_steps_{tag}.csv')
    mapping={'G333':'S0','b3_pair2':'S7','b2_pair2':'D0','G222':'D7'}
    other=other[other.arm.isin(mapping)].copy()
    other['arm']=other.arm.map(mapping)
    compare(a,other,'replay_grid_'+tag)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--tags',nargs='+',default=ALL)
    ap.add_argument('--simple',action='store_true')
    args=ap.parse_args()
    for tag in args.tags:
        full=not args.simple and tag in TAGS
        stage='h2' if full else 'baseline'
        data=execute(tag,stage,factory(full,args.smoke),44 if full else 4,smoke=args.smoke,store_points=True)
        if args.smoke:continue
        if tag in TAGS:anchors(tag,data)
        if full:
            audit=getdata('h2_quality',tag)
            assert audit.uid.nunique()==121 and (audit.discovery!=audit.domain).all()
            assert int(audit.matches.sum())==2*int(data[data.arm=='D7'].tiles.sum())
            save_audit('matched_'+tag,match_windows=int(audit.matches.sum()),zero_pairs=int(audit.zero.sum()),
                       post_quantization_relative_error=float(audit.post_error.sum()/(2*audit.applied.sum())),
                       max_relative_error=float(audit.max_rel_error.max()),target_fraction=float(audit.target_fraction.sum()/audit.matches.sum()),
                       control_fraction=float(audit.control_fraction.sum()/audit.matches.sum()),full_factorial=16,
                       fixed_group_variants=12,secondary_U2_variants=16,checked_against_direct_forward=True)
    print(stamp(),'END GRID19',flush=True)
if __name__=='__main__':main()