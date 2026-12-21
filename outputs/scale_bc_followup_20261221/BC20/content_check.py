"""Check identity controls in the local 2x2 intervention, without adding observations to full-run checkpoints."""
from bench import *
from paired import evaluate
from content20 import build
from contrasts20 import content20
@torch.inference_mode()
def check():
    tag='I27';m=model(tag)
    for dom in ['IDRiD','MAPLES']:
        r=next(k for k in ROSTER if k['domain']==dom and k['uid'] in ORIENT)
        uid=r['uid'];audit={}
        obs,a=evaluate(m,tag,r,'content20',True,build(tag,r,ORIENT[uid],audit))
        assert len(obs)==14
        ref=ARCH/'space20'/tag/(uid+'.npz')
        out={u['arm']:u for u in obs}
        old={u['arm']:u for u in json.loads(ref.with_suffix('.json').read_text())['rows']}
        with np.load(ref,allow_pickle=False) as v:
            names=v['arms'].tolist()
            b=v['targets']
            shared=sorted(set(names).intersection(a['arms']))
            for key in shared:
                np.testing.assert_array_equal(b[names.index(key),:2],a['targets'][a['arms'].index(key)])
                assert old[key]['cut']==out[key]['cut']
        assert len(shared)==6 and len(content20({k:r0['D1'] for k,r0 in out.items()}))==35
        print(dom,'checked',shared,'cells',audit['h_cells'],'energy',audit['h_actual']/audit['h_nominal'],
              'error',audit['h_error']/audit['h_size'],'worst',audit['h_worst'])
    print('PASS content')
if __name__=='__main__':check()
