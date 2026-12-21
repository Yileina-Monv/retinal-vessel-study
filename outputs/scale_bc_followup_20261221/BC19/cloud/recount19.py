"""Independent readback of cached per-point scores, thresholds, IDs and photo contrasts."""
import numpy as np,pandas as pd,sys,json,hashlib
from pathlib import Path
base=Path('/content/continuation')
ev=base/'evidence'
su=base/'summary'
ck=base/'checkpoints'
def data(p):return pd.read_csv(p,dtype={'uid':str},float_precision='round_trip',encoding='utf-8-sig')
def loadstage(stage,tag,narms,nimgs):
    a=data(ev/f'{stage}_{tag}.csv')
    assert len(a)==narms*nimgs and a.uid.nunique()==nimgs and a.arm.nunique()==narms
    assert not a.duplicated(['uid','arm']).any()
    assert a.tag.eq(tag).all() and a.n.gt(0).all()
    n_targets=n_orient=n_eval=0
    for uid,t in a.groupby('uid'):
        f=ck/stage/tag/(uid+'.npz')
        with np.load(f,allow_pickle=False) as ab:
            names=ab['arms'].tolist()
            cut=t.set_index('arm').loc[names]
            xx=ab['targets']
            pick=ab['pick']
        assert len(names)==narms and xx.shape==(narms,2,int(t.n.iloc[0]))
        assert np.isfinite(xx).all() and np.all(xx[:,1]>=xx[:,0])
        assert len(pick)==t.sites.iloc[0] and len(set(pick))==len(pick)
        assert ((cut.used_fp*1000)<=(cut.ring*15)).all()
        target=(xx.astype('float64')>cut.cut.to_numpy()[:,None,None])
        for i in (0,1):
            np.testing.assert_allclose(target[:,i].mean(1),cut['D'+str(i)],atol=1e-10,rtol=0)
            if len(pick):
                np.testing.assert_allclose(target[:,i][:,pick].mean(1),cut['site_D'+str(i)],atol=1e-10,rtol=0)
            else:assert cut['site_D'+str(i)].isna().all()
        n_targets+=xx.shape[2];n_orient+=len(pick);n_eval+=xx.shape[2]*narms
    assert n_orient==806
    if nimgs==121:assert n_targets==4909
    print(stage,tag,len(a),n_targets,n_orient,'OK',flush=True)
    return dict(images=nimgs,arms=narms,targets=n_targets,selected=n_orient,rows=len(a),target_condition_pairs=n_eval)
def check(stages):
    report={}
    for st,tags,arms,images in stages:
        report[st]={tag:loadstage(st,tag,arms,images) for tag in tags}
    return report
def confirm_panels():
    from scipy.optimize import linear_sum_assignment
    for t in ['I27','M27']:
        s=data(ev/f'scores19_{t}.csv')
        f=base/'panels'/f'{t}.json'
        lock=json.loads((su/f'panel_{t}_audit.json').read_text())
        assert hashlib.sha256(f.read_bytes()).hexdigest()==lock['panel_sha256']
        fixed=json.loads(f.read_text())
        for test in ['IDRiD','MAPLES']:
            a=s.loc[s.domain!=test].groupby('channel')[['s','d','energy0','energy1']].mean()
            rank=(a.s+a.d).sort_values(ascending=False,kind='stable').index.to_numpy()
            candidate,rest=rank[:32],rank[32:]
            assert candidate.tolist()==fixed[test]['target'] and fixed[test]['discovery']!=test
            energy=np.log(np.clip(np.sqrt(a[['energy0','energy1']].to_numpy()),1e-8,None))
            dif=energy[candidate,None]-energy[None,rest]
            ii,jj=linear_sum_assignment((dif**2).sum(2))
            assert rest[jj].tolist()==fixed[test]['control']
        audit=data(ev/f'h2_quality_{t}.csv')
        assert len(audit)==121 and (audit.domain!=audit.discovery).all()
    print('all four panels and matched controls reconstructed')
if __name__=='__main__':
    T=['I27','M27'];extra=['I28','I29','M28']
    stages=[('scales',T+extra,3,121),('green19',T,18,115),('positive',T,8,115),('residual',T,16,115),('confirm19',extra,16,115),('baseline',extra,4,121),('h2',T,44,121)]
    subset=[item for item in stages if item[0] in sys.argv[1:]] if len(sys.argv)>1 else stages
    result=check(subset)
    if len(subset)==len(stages):
        confirm_panels()
        (su/'readback_audit.json').write_text(json.dumps(result,indent=2))
    print('PASS per-point recount',sum(v['rows'] for obj in result.values() for v in obj.values()),'rows',flush=True)