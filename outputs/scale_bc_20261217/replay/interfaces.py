"""Transfer one skip or bottleneck only; hold all other decoder inputs fixed.

The intervention is downstream of encoding. Altering E1 at the decoder, for
example, does not change the later encoder states. Both directions, half steps
and a same-source roundtrip make interpolation and dose sensitivity visible.
"""
from common import *
from paired import collect,tail,read,interp,run
import argparse
KEYS=['E0','E1','E2','E3','B']

def crosses(m,t,verify):
    a=collect(m,t);b=collect(m,up(t,1.5))
    for dest,x,y in [('n',a,b),('z',b,a)]:
        def decode(skip):
            return read(tail(m,skip,'B'))
        base={k:x[k] for k in KEYS}
        y_on_x={k:interp(y[k],x[k].shape[-1]) for k in KEYS}
        loop={k:interp(interp(x[k],y[k].shape[-1]),x[k].shape[-1]) for k in KEYS}
        if verify:assert torch.equal(tail(m,base,'B'),x['logit'])
        yield dest+'_base',read(x['logit'])
        for key in KEYS:
            for mode,v in [('other',y_on_x[key]),('self',loop[key]),
                           ('half',torch.lerp(base[key],y_on_x[key],.5))]:
                yield dest+'_'+mode+'_'+key,decode({**base,key:v})
        # Coupled E1+E3 exchange selected from the initial local shape experiment.
        for mode,signals in [('other',y_on_x),('self',loop)]:
            yield dest+'_'+mode+'_E13',decode({**base,'E1':signals['E1'],'E3':signals['E3']})
            yield dest+'_'+mode+'_all',decode(signals)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    for t in a.tags:run('interfaces',t,a.smoke,(416,crosses))
