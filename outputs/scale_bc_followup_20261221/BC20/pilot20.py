"""Local smoke tests against the archived L4 endpoints. No cached substitutions."""
import space20 as s
from bench import *
import zipfile,io
from paired import evaluate
import phase20
def old(tag,uid,stage):
    with zipfile.ZipFile(ROOT/'BC19'/'received'/('BC19_'+stage+'.zip')) as z:
        p='checkpoints/'+stage+'/'+tag+'/'+uid
        with np.load(io.BytesIO(z.read(p+'.npz')),allow_pickle=False) as old:
            idx=old['arms'].tolist()
            values=old['targets']
            pick=old['pick']
        info={i['arm']:i for i in json.loads(z.read(p+'.json'))['rows']}
    return dict(zip(idx,values)),info,pick
@torch.inference_mode()
def main():
    tag='I27';m=model(tag)
    jobs=[next(r for r in ROSTER if r['domain']==ds and r['uid'] in ORIENT) for ds in ('IDRiD','MAPLES')]+[next(r for r in ROSTER if r['uid'] not in ORIENT)]
    out=[]
    for row in jobs:
        uid=row['uid'];ls=ORIENT.get(uid,[])
        print(stamp(),'probe',row['domain'],len(ls),flush=True)
        v,a=s.measure(m,tag,row,True)
        vals=dict(zip(a['arms'],a['targets']))
        rec={r['arm']:r for r in v['rows']}
        oldx,oldr,p=old(tag,uid,'residual' if ls else 'scales')
        np.testing.assert_array_equal(p,a['pick'])
        for k in ('z_orig','h_orig','z_e','h_e','z_space','h_space') if ls else ('z_orig','h_orig'):
            k0=k if ls else k[0]
            e=abs(vals[k][:2]-oldx[k0])
            dc=abs(rec[k]['cut']-oldr[k0]['cut'])
            print(k,'peak avg/max',round(float(e.mean()),6),round(float(e.max()),6),'cut',round(dc,6),'delta D1',round(rec[k]['D1']-oldr[k0]['D1'],7))
            assert e.mean()<.01 and dc<.01
            out.append(dict(domain=row['domain'],arm=k,mean_err=float(e.mean()),max_err=float(e.max()),cut_err=float(dc),D1=rec[k]['D1']-oldr[k0]['D1']))
        if ls:
            q,aa=evaluate(m,tag,row,'phase20',True,phase20.build(tag,row,ls,{}))
            assert len(q)==46
            for k in ['z_orig','h_orig']:
                np.testing.assert_array_equal(aa['targets'][aa['arms'].index(k)],vals[k][:2])
                assert rec[k]['cut']==next(i['cut'] for i in q if i['arm']==k)
            print('same device phase vs geometry D0/D1 and cuts exactly matched')
    save_audit('pilot20',matches=out,peakGB=torch.cuda.max_memory_allocated()/1e9)
    print(stamp(),'PASS PILOT')
if __name__=='__main__':main()
