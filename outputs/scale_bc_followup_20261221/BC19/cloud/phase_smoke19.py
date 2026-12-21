from grid19 import *
from paired import layout,batches,CORE
@torch.inference_mode()
def smoke():
    for tag in TAGS:
        net=model(tag)
        for d in DOMAINS:
            r=next(r for r in ROSTER if r['domain']==d)
            groups,*_=layout(Ref(r),False,(SIDE-CORE)//2)
            _,t=next(batches(norm(rgb(r['uid'])),groups,1,SIDE))
            audit={}
            gen=factory(True)(tag,r,None,audit)[1]
            with torch.autocast('cuda',dtype=torch.float16):
                data=dict(gen(net,t,True))
            assert len(data)==44 and torch.isfinite(torch.stack(list(data.values()))).all()
            print(stamp(),tag,d,'pass',len(data),'states; norm match relative error',audit['max_rel_error'],flush=True)
    print('ALL OK',flush=True)
if __name__=='__main__':smoke()