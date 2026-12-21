"""A single window only. Check original and synthetic equivalents before committing to the full comparisons."""
from bench import *
from paired import layout,batches,CORE
import readout20,kernel20,grid20,phase20
import contrasts20 as co
import effect20
@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(.63)
    row=next(r for r in ROSTER if r['uid'] in ORIENT and r['domain']=='IDRiD')
    tag='I27';m=model(tag)
    r=Ref(row)
    x=norm(rgb(row['uid']))
    groups,ids,local,nq,_,_=layout(r,False,(SIDE-CORE)//2)
    _,t=next(batches(x,groups[:1],1,SIDE))
    ix=np.flatnonzero(ids==0)
    qs=torch.tensor(2*(np.round(local[ix,::-1]*32)/32+.5)/SIDE-1,device=t.device,dtype=torch.float32)
    audit={}
    for obj in [readout20,kernel20,phase20,grid20]:
        name=obj.__name__
        print(stamp(),'PRECHECK',name)
        start=time.monotonic()
        with torch.autocast('cuda',dtype=torch.float16):
            if name=='readout20':
                a=torch.cat([obj.act(m,t,k,qs,True) for k in 'zh'])
                names=[k+'_'+mode for k in 'zh' for mode in readout20.RECS]
                v={k:float(row.mean()) for k,row in zip(names,a)}
            else:
                gen=obj.build(tag,row,ORIENT[row['uid']],audit)[1]
                v={}
                for k,u in gen(m,t,True):
                    assert k not in v and u.shape==(1,384,384)
                    v[k]=float(u.mean())
                if name=='kernel20':obj.weights20.cache_clear()
        assert len(v)==effect20.SIZE[name] and np.isfinite(list(v.values())).all()
        result=getattr(co,name)(v)
        assert set(co.SHORT[name]).issubset(result)
        for a,b,c,d,key in co.operators(name):
            assert all(k in v for k in [a,b,c,d])
        print('arms',len(v),'metrics',len(result),'seconds',round(time.monotonic()-start,3),'maxGB',round(torch.cuda.max_memory_allocated()/1.e9,3))
        torch.cuda.empty_cache()
    save_audit('precheck20',**audit)
    print(stamp(),'PASS PRECHECK')
if __name__=='__main__':main()
