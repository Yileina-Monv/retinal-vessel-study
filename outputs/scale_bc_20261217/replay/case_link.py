"""Associate paired-feature changes in one weight set with point transitions in the other.

The control outcomes use full sliding-window inference, the probes use centred
feature comparisons on equal fields of view. No test/development role is used.
"""
from stats import *
from decode import load

def score_changes(tag):
    a,df,layout=load(tag)
    cols=[];scores=[]
    weights=1/df.n.to_numpy()
    offset=0
    from decode import ridge
    for layer,width in layout.items():
        x=a[:,:,offset:offset+width];offset+=width
        v=np.empty(x.shape[:2])
        for ds in DM:
            use=(df.domain!=ds).to_numpy()
            assert not set(df.uid[use])&set(df.uid[~use])
            w=ridge(x[:,use].reshape(-1,width),np.tile(weights[use],2))
            v[:,~use]=x[:,~use]@w
        cols.extend(['change_'+layer,'native_'+layer,'zoom_'+layer])
        scores.extend([v[1]-v[0],v[0],v[1]])
    assert np.isfinite(scores).all()
    return df,np.stack(scores,1),cols

def compare(tag,outcome):
    ix,x,cols=score_changes(tag)
    p=rd('points_'+outcome)
    assert (p.uid==ix.uid).all()
    from decode import CACHE
    for uid,group in p.groupby('uid'):
        with np.load(CACHE/'layers'/tag/(uid+'.npz')) as cached:
            np.testing.assert_array_equal(cached['pos'],group[['y','x']].to_numpy())
    def logodds(q):
        a=np.clip(q,1e-6,1-1e-6)
        return np.log(a/(1-a))
    baseline=logodds(p.npeak.to_numpy())
    x=np.c_[x,baseline]
    cols=cols+['original_score']
    rows=[]
    for uid,g in p.groupby('uid'):
        for initial,state in [(0,'miss'),(1,'hit')]:
            a=g[g.dn==initial]
            positive=a.index[a.dz==1].to_numpy()
            negative=a.index[a.dz==0].to_numpy()
            if not len(positive) or not len(negative):continue
            left,right=np.meshgrid(positive,negative)
            left,right=left.ravel(),right.ravel()
            diff=x[left]-x[right]
            win=(diff>0)+.5*(diff==0)
            for subset,take in [('all',np.ones(len(left),bool)),('similar',np.abs(baseline[left]-baseline[right])<=.5)]:
                if not take.any():continue
                rows.append(dict(tag=tag,outcome=outcome,domain=g.domain.iloc[0],uid=uid,
                             initial=state,subset=subset,pairs=int(take.sum()),positive=len(np.unique(left[take])),
                             negative=len(np.unique(right[take])),**dict(zip(cols,win[take].mean(0)))))
    return pd.DataFrame(rows)

def summary(q):
    z=Results()
    for (target,ds,initial,subset),g in q.groupby(['outcome','domain','initial','subset']):
        tag='M27' if target=='I27' else 'I27'
        key=target+'_'+initial+'_'+subset
        part=g[g.tag==tag].set_index('uid').sort_index()
        shared=g[g.tag=='F0'].set_index('uid').sort_index()
        null=g[g.tag.isin(['R1','R2','R3'])].groupby('uid').mean(numeric_only=True)
        assert part.index.equals(shared.index) and part.index.equals(null.index)
        for k in ['change_E0','change_P2','change_E1','change_E2','change_E3','change_B',
                  'change_D3','change_D2','change_D0','change_logit','native_E3','native_D2','original_score']:
            for source,t in [(tag,part),('F0',shared),('Ravg',null)]:
                z.set(source,ds,key)
                z.put(k,t[k],100)
            z.set(tag,ds,key+'_minus_random')
            z.put(k,part[k],100,null[k])
        z.set(tag,ds,key)
        for a,b in [('change_E3','change_E1'),('change_E3','native_E3'),
                    ('change_D2','native_D2'),('change_D2','change_E3')]:
            z.put(a+'-vs-'+b,part[a],100,part[b])
    z.save('case_link')

if __name__=='__main__':
    blocks=[]
    for target in PRIMARY:
        for src in [('I27' if target=='M27' else 'M27'),'F0','R1','R2','R3']:
            blocks.append(compare(src,target))
            print(src,'->',target,len(blocks[-1]),flush=True)
    data=pd.concat(blocks,ignore_index=True)
    data.to_csv(DATA/'case_link.csv',encoding='utf-8-sig',index=False)
    summary(data)
