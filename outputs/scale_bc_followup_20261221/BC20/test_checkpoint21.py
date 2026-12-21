"""CPU only, no CUDA import or clinical images. Exercise corruption, resume, isolation and two clients."""
import io,json,tempfile
from pathlib import Path
import numpy as np
from drive_checkpoint21 import Store,encode,bundle,checked,validate
from colab_l4 import check_device
class Fake:
    def __init__(self,gpu):self.cuda=self;self.gpu=gpu
    def is_available(self):return self.gpu is not None
    def device_count(self):return int(self.is_available())
    def get_device_name(self,i):return self.gpu
def expect_error(fn,type_):
    try:fn()
    except type_:return
    raise AssertionError('Expected '+str(type_))
def fixture():
    keys=['h_orig','z_orig']+['x'+str(i) for i in range(22)]
    uid='012345abcdef'
    a=dict(uid=uid,tag='I27',D0=0.,D1=.5,site_D1=1.,site_D0=0.,used_fp=1,ring=100,n=2,cut=.6)
    blob=encode(dict(audit=dict(uid=uid,tag='I27',sites=1),rows=[dict(a,arm=key) for key in keys]))
    b=io.BytesIO()
    np.savez_compressed(b,pick=np.array([0]),arms=keys,targets=np.array([[[.6-1.e-5,.3],[.7,.6]]]*len(keys),np.float64))
    return uid,blob,b.getvalue()
def main():
    check_device(Fake('NVIDIA L4'))
    for device in [None,'NVIDIA GeForce RTX 5080','Tesla T4','A100']:
        expect_error(lambda:check_device(Fake(device)),RuntimeError)
    uid,j,b=fixture()
    with tempfile.TemporaryDirectory() as name:
        d=Path(name)
        a=Store(d,{'version':1})
        a.status('running',completed=0)
        p=a.store('grid20','I27',uid,j,b)
        good=p.read_bytes()
        assert checked(good)['scores.npz']==b
        assert a.restore('grid20','I27',d/'vm1',{uid})=={uid}
        assert (d/'vm1'/(uid+'.npz')).read_bytes()==b
        p.write_bytes(good[:34])
        assert a.restore('grid20','I27',d/'vm2',{uid})==set()
        p.write_bytes(good)
        fresh=Store(d,{'version':1})
        assert fresh.restore('grid20','I27',d/'vm3',{uid})=={uid}
        expect_error(a.own,RuntimeError)
        other=Store(d,{'version':2})
        assert other.restore('grid20','I27',d/'vm4',{uid})==set()
        expect_error(lambda:validate('grid20','I28',uid,j,b),AssertionError)
        expect_error(lambda:checked(bundle({'../escape':b})),AssertionError)
        assert fresh.save_result('test',{'x':j}).endswith('.zip')
    print('PASS L4-only, same-environment resume, corruption, private storage, no stale writer, no path escape')
if __name__=='__main__':main()
