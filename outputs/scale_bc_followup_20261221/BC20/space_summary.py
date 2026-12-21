"""Reconstruct every hit from the native-window saved score. Compare registered lines, adjacency, and interventions."""
from photo20 import *
import itertools
META=BASE/'continuation'
OUT=META/'summary'/'space20'
OUT.mkdir(exist_ok=True,parents=True)
BAS=['orig','e','space']
PAIRS=[('tan','normal'),('rot_a','rot_b'),('toward','away'),('inner','outer')]
PARTS=[('core','rim'),('local','remote')]
def vectors(pos):
    point_index={tuple(pt):ii for ii,pt in enumerate(pos)}
    edges=[];intern=[]
    for i,(y,x) in enumerate(pos.tolist()):
        links=[point_index[ky] for dy,dx in itertools.product([-1,0,1],repeat=2) if (dy or dx) and (ky:=(y+dy,x+dx)) in point_index]
        edges.extend((i,k) for k in links if k>i)
        if len(links)==2:
            a,b=pos[links].astype(float)-pos[i]
            if a@b<=-.5*np.linalg.norm(a)*np.linalg.norm(b)+1.e-7:intern.append([i]+links)
    return np.array(edges,int).reshape(-1,2).T,np.array(intern,int).reshape(-1,3).T
def lineprofile(y,ticks,cut):
    # Trim the argmax search to +/-3 to avoid selecting a distant flank. Ties nearest first.
    mid=len(ticks)//2
    keep=np.flatnonzero(np.abs(ticks)<=3)
    keep=keep[np.argsort(np.abs(ticks[keep]),kind='stable')]
    q=keep[np.argmax(y[:,keep],axis=1)]
    peak=y[np.arange(len(q)),q]
    disp=np.abs(ticks[q])
    base=y[:,np.abs(ticks)>=3].mean(1)
    height=peak-base
    level=(peak+base)/2.
    width=np.full(len(peak),np.nan)
    for i,k in enumerate(q):
        if height[i]<=1.e-6:continue
        z=y[i]
        pre=np.flatnonzero(z[:k]<=level[i])
        post=np.flatnonzero(z[k+1:]<=level[i])
        if pre.size and post.size:
            u=pre[-1];v=k+1+post[0]
            left=ticks[u]+.25*(level[i]-z[u])/(z[u+1]-z[u])
            right=ticks[v]-.25*(level[i]-z[v])/(z[v-1]-z[v])
            assert right>=left
            width[i]=right-left
    assert np.all(peak>=y[:,mid]-1.e-7)
    return dict(center=y[:,mid],flank=base,center_contrast=y[:,mid]-base,peak=peak,rel_peak=peak-cut,
                peak_margin=log20(peak)-log20(cut),peak_above=(peak>cut).astype(float),
                disp=disp,shift_gt1=(disp>1).astype(float),width=width,
                offset_penalty=peak-y[:,mid],hitting_center=(y[:,mid]>cut).astype(float))
def compare20(a,b,key):
    out={}
    for k in a:
        ok=np.isfinite(a[k])&np.isfinite(b[k])
        out[key+k]=mm20(b[k][ok].astype(float)-a[k][ok])
    return out
def inspect(f,stage='space20'):
    r=json.loads(f.read_text())
    a=r['audit']
    uid,dom,tag=a['uid'],a['domain'],a['tag']
    assert f.stem==uid and f.parent.name==tag
    d={v['arm']:v for v in r['rows']}
    with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:
        keys=z['arms'].tolist()
        pick=z['pick']
        x=z['targets'].astype(float)
        assert set(keys)==set(d) and len(set(keys))==len(keys)
        assert x.shape==(len(keys),4,len(z['pos'])) and (np.diff(x,axis=1)>=0).all()
        cut=np.array([d[k]['cut'] for k in keys])
        ring=d[keys[0]]['ring']
        bg=z['bg_top'].astype(float)
        assert bg.shape[1]==1+(15*int(ring))//1000
        np.testing.assert_array_equal(bg[:,0],cut)
        np.testing.assert_array_equal((bg>cut[:,None]).sum(1),[d[k]['used_fp'] for k in keys])
        hit=x>cut[:,None,None]
        assert len(pick)==a['sites'] and len(set(pick))==len(pick)
        for i in range(4):
            np.testing.assert_allclose(hit[:,i].mean(1),[d[k]['D'+str(i)] for k in keys],atol=1e-10,rtol=0)
            if len(pick):np.testing.assert_allclose(hit[:,i][:,pick].mean(1),[d[k]['site_D'+str(i)] for k in keys],atol=1e-10,rtol=0)
        H=dict(zip(keys,hit))
        X=dict(zip(keys,x))
        L=dict(zip(z['profiles'].tolist(),z['line'].astype(float)))
        ticks=z['line_ticks']
        line_ok=z['line_ok']
        pos=z['pos']
        for k,v in L.items():np.testing.assert_allclose(v[:,16],X[k][0,pick],atol=2.e-6,rtol=0)
    headline=dict(uid=uid,domain=dom,tag=tag)
    geometry=[];inter=[];profiles=[]
    for scope,ix in [('all',np.arange(len(pos))),('near115',np.arange(len(pos)) if len(pick) else []),('oriented',pick)]:
        if not len(ix):continue
        z=H['z_orig'][:,ix];h=H['h_orig'][:,ix]
        lost=z[1]&~h[1]
        g=dict(**headline,scope=scope,n=len(ix),n_lost=lost.sum())
        for j in range(4):
            g.update({f'z_D{j}':mm20(z[j]),f'h_D{j}':mm20(h[j]),f'net_D{j}':mm20(h[j])-mm20(z[j]),
                      f'lost_D{j}':mm20(z[j]&~h[j]),f'new_D{j}':mm20(h[j]&~z[j]),f'rehit_D{j}':mm20(h[j,lost])})
            if len(pick) and scope!='all':
                g['save_D'+str(j)]=mm20(H['h_e'][j,ix])-mm20(h[j])
                g['harm_D'+str(j)]=mm20(z[j])-mm20(H['z_e'][j,ix])
        for j in (0,2,3):g['gap_change_D'+str(j)]=g['net_D'+str(j)]-g['net_D1']
        g['h_margin']=mm20(log20(X['h_orig'][1,ix])-log20(d['h_orig']['cut']))
        g['z_margin']=mm20(log20(X['z_orig'][1,ix])-log20(d['z_orig']['cut']))
        g['margin']=g['h_margin']-g['z_margin']
        g['score']=mm20(log20(X['h_orig'][1,ix])-log20(X['z_orig'][1,ix]))
        g['cut']=log20(d['h_orig']['cut'])-log20(d['z_orig']['cut'])
        assert abs(g['margin']-g['score']+g['cut'])<1.e-8
        geometry.append(g)
        if not len(pick) or scope=='all':continue
        for ep in (1,0):
            zh=z[ep];hh=h[ep];ll=zh&~hh
            q=dict(**headline,scope=scope,endpoint='D'+str(ep),n=len(ix),n_lost=ll.sum())
            for op,k,orig,sign in [('rescue','h',hh,1),('reverse','z',zh,-1)]:
                temp={}
                for label in ['e','space']+list(itertools.chain.from_iterable(PAIRS+PARTS)):
                    key=k+'_'+label
                    value=H[key][ep,ix]
                    temp[label]=sign*(mm20(value)-mm20(orig))
                    temp['L_'+label]=mm20((value if sign==1 else ~value)[ll])
                    temp['peak_'+label]=sign*mm20(log20(X[key][ep,ix])-log20(X[k+'_orig'][ep,ix]))
                    temp['cut_'+label]=sign*(log20(d[key]['cut'])-log20(d[k+'_orig']['cut']))
                    temp['margin_'+label]=temp['peak_'+label]-temp['cut_'+label]
                for i,j in PAIRS:
                    for pref in ['','L_','margin_','peak_','cut_']:temp[pref+i+'_minus_'+j]=temp[pref+i]-temp[pref+j]
                for i,j in PARTS:
                    temp[i+'_avg']=.5*(temp[i]+temp['space']-temp[j])
                    temp[j+'_avg']=.5*(temp[j]+temp['space']-temp[i])
                    temp[i+'_interaction']=temp['space']-temp[i]-temp[j]
                    assert abs(temp[i+'_avg']+temp[j+'_avg']-temp['space'])<1.e-9
                q.update({op+'_'+k:v for k,v in temp.items()})
            inter.append(q)
    edges,internal=vectors(pos)
    u,b=edges;i,j,k=internal
    adj=dict(**headline,n=len(pos),n_edges=len(u),n_inter=len(i))
    for ep in [0,1]:
        for nm,arm in [('z','z_orig'),('h','h_orig'),('he','h_e'),('ze','z_e')]:
            if arm not in H:continue
            v=H[arm][ep]
            adj[nm+'_pair_D'+str(ep)]=mm20(v[u]&v[b])
            adj[nm+'_gap_D'+str(ep)]=mm20(~v[i]&v[j]&v[k])
            adj[nm+'_triple_D'+str(ep)]=mm20(v[i]&v[j]&v[k])
            adj[nm+'_straddle_D'+str(ep)]=mm20(v[j]&v[k])
        for k0 in ['pair','gap','triple','straddle']:
            tail='_'+k0+'_D'+str(ep)
            adj['net'+tail]=adj['h'+tail]-adj['z'+tail]
            if len(pick):
                adj['save'+tail]=adj['he'+tail]-adj['h'+tail]
                adj['harm'+tail]=adj['z'+tail]-adj['ze'+tail]
    if len(pick):
        prof={k:lineprofile(v,ticks,d[k]['cut']) for k,v in L.items()}
        lost=H['z_orig'][1,pick]&~H['h_orig'][1,pick]
        for which,s in [('all',line_ok),('lost',line_ok&lost),('unlost',line_ok&~lost)]:
            q=dict(**headline,subset=which,n=int(s.sum()))
            for name,a0,b0 in [('net','z_orig','h_orig'),('save','h_orig','h_e'),('harm','z_e','z_orig')]:
                a1={k:y[s] for k,y in prof[a0].items()}
                b1={k:y[s] for k,y in prof[b0].items()}
                q.update(compare20(a1,b1,name+'_'))
                q['n_width_'+name]=int(sum(np.isfinite(a1['width'])&np.isfinite(b1['width'])))
                if name=='net':
                    for how,obj in [('z_',a1),('h_',b1)]:
                        for k,v in obj.items():q[how+k]=mm20(v[np.isfinite(v)])
                    if len(a1['center']):
                        assert abs(q['net_center']-q['net_peak']+q['net_offset_penalty'])<1.e-9
            for key in ['h_orig','z_orig','h_e']:
                v=prof[key]
                above=v['peak_above']>0
                away=v['disp']>1
                q[key+'_off_hit']=mm20((above&away)[s])
                q[key+'_near_hit']=mm20((above&~away)[s])
                q[key+'_low']=mm20((~above)[s])
            profiles.append(q)
    return geometry,inter,adj,profiles,a
def main(tags):
    g=[];d=[];a=[];p=[];q=[]
    for tag in tags:
        src=META/'checkpoints'/'space20'/tag
        files=sorted(src.glob('*.json'));assert len(files)==121
        for f in files:
            gg,dd,aa,pp,qq=inspect(f)
            g+=gg;d+=dd;a.append(aa);p+=pp;q.append(qq)
        print('checked',tag,len(files),flush=True)
    qual=pd.json_normalize(q)
    save20(qual,OUT/'quality.csv')
    print('audit total',len(q),'edited',qual.edited.sum(),'tiles',qual.tiles.sum(),flush=True)
    audit=[]
    for name,_ in PAIRS:
        for k in 'zh':
            v=k+'_'+name+'.'
            part=dict(arm=k+'_'+name,n=int(qual[v+'eligible'].sum()),matched=int(qual[v+'active'].sum()),
                      mean_L2_error=qual[v+'difference'].sum()/qual[v+'l2'].sum(),worst=qual[v+'worst'].max(),
                      portion_energy=qual[v+'matched_energy'].sum()/qual[v+'before_energy'].sum())
            audit.append(part)
            assert part['mean_L2_error']<.001
    save20(pd.DataFrame(audit),OUT/'sector_check.csv')
    log=[]
    for title,records,cats,main_cols in [
      ('geometry',g,['scope'],['net_D0','net_D1','net_D2','net_D3','gap_change_D2','gap_change_D3','rehit_D2','rehit_D3','score','cut','margin','save_D1','save_D3']),
      ('adjacency',a,[],['net_pair_D1','net_gap_D1','net_triple_D1','net_straddle_D1','save_pair_D1','save_gap_D1','net_pair_D0','net_gap_D0']),
      ('profile',p,['subset'],['net_center','net_peak','net_offset_penalty','net_disp','net_shift_gt1','net_width','net_center_contrast','net_flank','net_rel_peak','net_peak_margin','net_peak_above','h_orig_low','h_orig_off_hit','h_orig_near_hit','save_disp','save_peak','save_center','save_rel_peak','save_peak_margin','save_width']),
      ('direction',d,['scope','endpoint'],[op+'_'+m for op in ['rescue','reverse'] for m in ['e','space','tan','normal','tan_minus_normal','rot_a_minus_rot_b','toward_minus_away','inner','outer','inner_minus_outer','core','rim','core_avg','rim_avg','local','remote','local_avg','remote_avg','L_tan_minus_normal','L_inner_minus_outer']])]:
        df=pd.DataFrame(records)
        labels=[k for k in df if k not in ['tag','domain','uid','n']+cats and not k.startswith('n_')]
        raw=[k for k in labels if k in ['score','cut','margin','z_margin','h_margin'] or
             k.endswith(('_width','_disp','_peak_margin')) or (title=='direction' and any(n in k for n in ['_margin_','_cut_','_peak_']))]
        totals=df.groupby(cats+['domain','tag'])[[j for j in df if j=='n' or j.startswith('n_')]].sum().reset_index()
        save20(totals,OUT/(title+'_counts.csv'))
        save20(df,OUT/(title+'_paired.csv'))
        summary=aggregate20(df,cats,labels,raw)
        summary=summary[summary.images>0]
        save20(summary,OUT/(title+'_summary.csv'))
        primary=summary[summary.weight==('avg5' if len(tags)==5 else 'first2' if set(tags)==set(FIRST) else tags[0])]
        if title=='geometry':groups=['all','oriented']
        elif title=='profile':groups=['all','lost']
        elif title=='direction':groups=['oriented']
        else:groups=['']
        lines=[]
        for gg in groups:
            v=primary
            if title=='direction':v=v[(v.scope==gg)&(v.endpoint=='D1')]
            if title=='profile':v=v[v.subset==gg]
            if title=='geometry':v=v[v.scope==gg]
            lines.append(title+' '+gg+'\n'+line20(v,main_cols))
        (BASE/('space_'+title+'.txt')).write_text('\n'.join(lines))
        log+=lines
        print(title,len(df),len(summary),flush=True)
    (OUT/'report.txt').write_text('\n'.join(log))
    pack20(list(OUT.glob('*'))+[BASE/'space20.py',BASE/'space_summary.py',BASE/'photo20.py',BASE/'plan.md',BASE/'space_notes.md'],BASE,'space_summary'+str(len(tags)))
    print('END space_summary',tags)
if __name__=='__main__':main(sys.argv[1:] or TAGS20)
