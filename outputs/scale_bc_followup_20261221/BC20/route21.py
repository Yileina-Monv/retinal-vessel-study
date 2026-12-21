"""Transfer the change produced at E0/E1 through selected decoder inputs, keeping the image scale fixed."""
from bench import *
from green19 import replace,encode,edits,CORE
from space20 import anchors,sectors,HALF
from kernel20 import weights20,altered
from photo20 import pack20

def predict(m,s):
    return replace(m,s,s['E3'])

def choose(a,b,index):
    return {key:b[key] if (index & bit) else a[key] for key,bit in
            [('E0',4),('E1',4),('E2',4),('E3',2),('B',1)]}

def build(tag,row,ls,audit):
    r=Ref(row)
    A=anchors(r,ls) if ls else None
    if ls:
        rgb0=norm(rgb(row['uid']))
        d=next(edits(rgb0,ls,row['scale_px']))[1:2]
        padded=F.pad(d,(HALF,HALF+CORE,HALF,HALF+CORE))
    else:padded=None
    audit.update(tiles=0,edited=0,h_local_cells=0,z_local_cells=0)
    def generator(m,t,check,groups):
        assert len(groups)==len(t)==1 and t.shape[-1]==SIDE
        audit['tiles']+=1
        diff=None
        if padded is not None:
            y,x=groups[0]*CORE
            plane=padded[:,y:y+SIDE,x:x+SIDE]
            if bool(torch.any(plane!=0)):
                diff=torch.zeros_like(t)
                diff[:,1:2]=plane
                audit['edited']+=1
        for key,factor in [('h',1.5),('z',2/3)]:
            x0=up(t,STEPS[key])
            a=encode(m,x0)
            base=predict(m,a)
            if check:assert torch.equal(base,back(m(x0),SIDE))
            yield key+'_orig',base
            raw=a['E3']
            map_=sectors(A,groups[0],raw.shape[-1]) if A is not None else None
            cells=None
            if map_ is not None:
                cells=torch.as_tensor(map_[0],device=raw.device)
                audit[key+'_local_cells']+=len(cells)
            if diff is not None:
                xe=up(t-diff,STEPS[key])
                e0=encode(m,xe)['E3'].float()
            for operator in ['change','sham']:
                name=key+'_'+operator+'_'
                w=weights20(m,factor,operator)
                b=altered(m,a,x0,w,0,2)
                for flag in range(1,8):
                    state=choose(a,b,flag)
                    out=predict(m,state)
                    if flag==2:
                        via=out
                        if check:assert torch.equal(out,replace(m,a,b['E3']))
                    if check and flag==7:assert torch.equal(out,predict(m,b))
                    if check and flag==5:assert torch.equal(out,replace(m,b,a['E3']))
                    yield name+str(flag),out
                da=b['E3'].float()-raw.float()
                if diff is not None:
                    # Both altered() calls start before E0. No unedited activation
                    # can be reused by the encoder of the edited frame.
                    e1=altered(m,{},xe,w,0,2)['E3'].float()
                    de=e1-e0
                    dg=(b['E3'].float()-e1)-(raw.float()-e0)
                    torch.testing.assert_close(de+dg,da,atol=6.e-6,rtol=2.e-6)
                    with torch.autocast('cuda',enabled=False):
                        se=(raw.float()+de).clamp_min(0).to(raw.dtype)
                        sg=(raw.float()+dg).clamp_min(0).to(raw.dtype)
                    yield name+'E',replace(m,a,se)
                    yield name+'G',replace(m,a,sg)
                else:
                    de=da
                    yield name+'E',via
                    yield name+'G',base
                if cells is None:yield name+'localE',base
                else:
                    with torch.autocast('cuda',enabled=False):
                        local=de.flatten(2).index_select(2,cells)-de.mean((2,3)).unsqueeze(-1)
                        before=raw.flatten(2)
                        after=(before.index_select(2,cells).float()+local).clamp_min(0).to(raw.dtype)
                        region=before.index_copy(2,cells,after).view_as(raw)
                    yield name+'localE',replace(m,a,region)
                del b,state,via
            # Apply the other endpoint's identical kernels as a same-treatment negative control.
            for operator in ['change','sham']:
                alt=weights20(m,2/3 if key=='h' else 1.5,operator)
                yield key+'_other_'+operator,predict(m,altered(m,a,x0,alt,0,2))
            del a,x0
    return SIDE,generator,True

def run(tag,smoke=False):
    stage='route21'
    data=execute(tag,stage,build,46,store_points=True,smoke=smoke)
    weights20.cache_clear()
    ref='early_ref21' if (RAW/f'early_ref21_{tag}.csv').is_file() else 'kernel20'
    hist=getdata(ref,tag)
    # All three replicated endpoints must equal the older kernel intervention.
    for new,previous in [('orig','orig'),('change_7','change_early'),('sham_7','sham_early')]:
        for arm in 'zh':
            a=data[data.arm.eq(arm+'_'+new)].set_index('uid').sort_index()
            b=hist[hist.arm.eq(arm+'_'+previous)].set_index('uid').loc[a.index]
            for m in ['D0','D1','D1_5','D1_30','used_fp','ring','n','cut','site_D1']:
                np.testing.assert_allclose(a[m],b[m],atol=1.e-12,rtol=0,equal_nan=True)
    print('matched ordinary and early kernel endpoints',tag,flush=True)
    if not smoke:
        folder=ARCH/stage/tag
        pack20(list(folder.glob('*.json'))+list(folder.glob('*.npz')),META,stage+'_'+tag)
    print(stamp(),'GPU max',round(torch.cuda.max_memory_allocated()/1.e9,2),'GB',flush=True)
if __name__=='__main__':
    if '--smoke' in sys.argv:run('I27',True)
    for tag in ALL if '--all' in sys.argv else [k for k in sys.argv if k in ALL]:run(tag)
    print(stamp(),'END route21')
