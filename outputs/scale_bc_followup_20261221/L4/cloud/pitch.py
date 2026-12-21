"""Single-stage pitch swaps with independently controlled pooling and upsampling.
All samples remain on the same 3x lattice, GN is shared over phases.
"""
from support import *
from paired import run
from lattice import pack,merge,encode,decode,block,validate,run_grid
from gridded import back
import argparse
def reencode(m,skips,j,base,other):
    retained=list(skips[:j+1])
    x=merge(F.max_pool2d(pack(skips[j],other),2),other)
    for i in range(j+1,5):
        x=block(x,m.encoders[i],base,True)
        if i<4:
            retained.append(x)
            x=merge(F.max_pool2d(pack(x,base),2),base)
    return x,retained
def predictions(m,t,verify):
    n=t.shape[-1];x=up(t,3)
    assert n==384
    if verify:validate(m,t,x,None)
    yield 'native',back(m(t),n)
    yield 'zoom',back(m(up(t,1.5)),n)
    for p in [3,2]:
        y=merge(m(pack(x,p)),p)
        yield 'sep'+str(p),back(y,n)
        if p==3:yield 'unpacked_native',back(y[:,:,1::3,1::3],n)
    del y
    for base,other in [(3,2),(2,3)]:
        state=encode(m,x,base,base)
        for e,h in [(base,base),(base,other)]:
            alt=state if e==h else encode(m,x,e,h)
            for d in [base,other]:
                yield f'G{e}{h}{d}',back(decode(m,alt,h,d),n)
        del alt
        for j in range(4):
            change={'H'+str(j):other}
            different=reencode(m,state[1],j,base,other)
            if verify:
                full=encode(m,x,base,base,True,change)
                for u,v in zip([full[0],*full[1]],[different[0],*different[1]]):assert torch.equal(u,v)
                del full
            for name,a,k in [('pair',different,change),('pool',different,None),('up',state,change)]:
                z=decode(m,a,base,base,True,k)
                if verify and name=='pair':
                    assert torch.equal(z,run_grid(m,x,base,base,base,details=change))
                yield f'b{base}_{name}{j}',back(z,n)
            del different,z
def summarize():
    out=[];anchor={};sample=[]
    for tag in TAGS:
        a=read('pitch_steps_'+tag)
        assert len(a)==121*37 and not a.duplicated(['uid','arm']).any() and set(a.tag)=={tag}
        testscores(a)
        assert len(set(a.arm))==37 and set(a.uid)=={r['uid'] for r in ROSTER}
        keep=a[~a.arm.str.startswith('b')].copy()
        assert len(keep)==121*13
        write(keep,RAW/('matched_'+tag+'.csv'))
        anchor[tag]=int(len(keep))
        for ds,g in a.groupby('domain'):
            for name in ['D1','D0','fixed_D1','D1_5','D1_30','auc','center_z','tail_z']:
                q=g.pivot(index='uid',columns='arm',values=name)
                assert not q.isna().any().any()
                def add(k,v):row(out,tag,ds,name,k,v,'logit' if name.endswith('_z') else 'pp',1 if name.endswith('_z') else 100)
                add('zoom',q.zoom-q.native)
                add('independent',q.sep2-q.sep3)
                add('native_check',q.unpacked_native-q.native)
                add('all',q.G222-q.G333)
                codes=['G'+''.join('2' if m&(1<<i) else '3' for i in range(3)) for m in range(8)]
                avg=decomp(q[codes],[1,2,4],['encoder','hops','decoder'])
                for k in avg:add(k,avg[k])
                for j in range(4):
                    terms={}
                    for key in ['pair','pool','up']:
                        only=q[f'b3_{key}{j}']-q.G333
                        rev=q.G222-q[f'b2_{key}{j}']
                        add(key+str(j)+'_only',only);add(key+str(j)+'_remove',rev)
                        add(key+str(j)+'_mean',.5*(only+rev))
                        terms[key]=only,rev
                    for k,suf in [(0,'only'),(1,'remove')]:
                        p,pool,u=[terms[z][k] for z in ['pair','pool','up']]
                        add(f'int{j}_'+suf,p-pool-u)
                        add(f'share_pool{j}_'+suf,.5*(pool+p-u))
                        add(f'share_up{j}_'+suf,.5*(u+p-pool))
                    if name=='D1':
                        sample.append(pd.DataFrame(dict(tag=tag,domain=ds,stage=j,only=terms['pair'][0],remove=terms['pair'][1],pool_only=terms['pool'][0],up_only=terms['up'][0],pool_remove=terms['pool'][1],up_remove=terms['up'][1])).reset_index())
    write(pd.concat(sample),RAW/'pitch_images.csv')
    combined('pitch',[pd.DataFrame(out)],['D1'],['all','hops','pair0_mean','pair1_mean','pair2_mean','pair3_mean'])
    save_audit('pitch',arms=37,images=121,weights=2,matched_rows=anchor,full_reencode_verified=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--summary',action='store_true')
    arg=ap.parse_args()
    if not arg.summary:
        for tag in TAGS:run('pitch_steps',tag,arg.smoke,(384,predictions))
    if not arg.smoke:summarize()