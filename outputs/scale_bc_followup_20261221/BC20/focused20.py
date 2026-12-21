"""Post-pilot sensitivity and attribution checks declared in readout_notes.md."""
from space_summary import lineprofile
from photo20 import *
ROOT=BASE/'continuation'
OUT=ROOT/'summary'/'focused20'
def evaluate(fn):
    msg=json.loads(fn.read_text())
    rec={v['arm']:v for v in msg['rows']}
    k=rec['z_orig']
    meta={i:k[i] for i in ['uid','tag','domain']}
    with np.load(fn.with_suffix('.npz'),allow_pickle=False) as z:
        p=z['pick']
        if len(p)==0:return [],[],[],[]
        x=dict(zip(z['arms'].tolist(),z['targets'][:,1][:,p].astype('float64')))
        lines=dict(zip(z['profiles'].tolist(),z['line'].astype('float64')))
        ticks=z['line_ticks']
        live=z['line_ok']
    c={k:r['cut'] for k,r in rec.items()}
    hit={k:xx>c[k] for k,xx in x.items()}
    z,h,e=hit['z_orig'],hit['h_orig'],hit['h_e']
    L=z&~h
    groups={'all':live,'lost':L&live,'found':~z&h&live,'stable':z&h&live,'miss':~z&~h&live,
            'rescued':L&e&live,'unrescued':L&~e&live}
    prof={k:lineprofile(a,ticks,c[k]) for k,a in lines.items()}
    runs=[];traces=[];deltas=[];hits=[]
    for name,choose in groups.items():
        result=dict(**meta,kind=name,n=int(sum(choose)),n_full=len(p))
        for code,i,j in [('over','z_orig','h_orig'),('return','h_orig','h_e'),('away','z_orig','z_e')]:
            a=prof[i];b=prof[j]
            mask=choose&np.isfinite(a['width'])&np.isfinite(b['width'])
            t0=choose&np.isfinite(a['width']);t1=choose&np.isfinite(b['width'])
            result.update({code+'_n_valid':int(sum(mask)),code+'_width_rate':mm20(mask[choose]),
                           code+'_width1':mm20(b['width'][mask]),code+'_width0':mm20(a['width'][mask]),
                           code+'_width_valid_a':mm20(t0[choose]),code+'_width_valid_b':mm20(t1[choose])})
            for var in ['peak','center','width','disp','rel_peak','offset_penalty','peak_above','center_contrast']:
                ok=mask if var=='width' else choose
                result[code+'_'+var]=mm20(b[var][ok]-a[var][ok])
            result[code+'_delta_cut']=c[j]-c[i] if choose.any() else np.nan
            result[code+'_pos_peak']=mm20(b['peak'][choose]>a['peak'][choose])
            result[code+'_wider']=mm20(b['width'][mask]>a['width'][mask])
            result[code+'_above_no_shift']=mm20((b['peak_above'][choose]>0)&(b['disp'][choose]<=1.))
        runs.append(result)
        if name in ['all','lost','rescued','unrescued','stable','miss','found']:
            tr=dict(**meta,kind=name,n=int(sum(choose)))
            for a in ['z_orig','h_orig','h_e']:
                yy=lines[a][choose]
                if len(yy):curve=yy.mean(0)
                else:curve=np.full(len(ticks),np.nan)
                tr[a+'_cut']=c[a] if len(yy) else np.nan
                for j,v in enumerate(curve):tr[a+'_'+str(j)]=v
            traces.append(tr)
    for head,sgn in [('h',1.),('z',-1.)]:
        orig=head+'_orig';p0=hit[orig]
        body=dict(**meta,arm=head)
        for suffix in ['core','rim','local','remote','space','inner','outer','tan','normal','toward','away','e']:
            alt=head+'_'+suffix
            f=hit[alt]
            a=x[alt]>c[orig]
            b=x[orig]>c[alt]
            score=sgn*.5*(mm20(a)-mm20(p0)+mm20(f)-mm20(b))
            cut=sgn*.5*(mm20(b)-mm20(p0)+mm20(f)-mm20(a))
            net=sgn*(mm20(f)-mm20(p0))
            assert abs(score+cut-net)<1.e-10
            body.update({suffix+'_score':score,suffix+'_cut':cut,suffix+'_net':net,suffix+'_fixed':sgn*(mm20(a)-mm20(p0))})
        for j,k in [('inner','outer'),('tan','normal'),('toward','away')]:
            for m in ['score','cut','net','fixed']:body[j+'diff_'+m]=body[j+'_'+m]-body[k+'_'+m]
        for j,k in [('core','rim'),('local','remote')]:
            for m in ['score','cut','net']:
                body[j+'_avg_'+m]=.5*(body[j+'_'+m]+body['space_'+m]-body[k+'_'+m])
                body[k+'_avg_'+m]=.5*(body[k+'_'+m]+body['space_'+m]-body[j+'_'+m])
        deltas.append(body)
    for name in ['e','space','core','rim','local','remote','inner','outer','tan','normal']:
        u=hit['h_'+name];r=hit['z_'+name]
        v=paired20(z,h,u,r)
        hits.append(dict(**meta,kind=name,n=len(p),n_L=sum(L),n_saved=sum(u&L),n_both=sum(u&~r&L),**v))
    return runs,traces,deltas,hits
def main(tags):
    rows=[];trace=[];part=[];loc=[]
    for tag in tags:
        files=sorted((ROOT/'checkpoints'/'space20'/tag).glob('*.json'))
        assert len(files)==121
        for fn in files:
            r,t,d,h=evaluate(fn)
            rows+=r;trace+=t;part+=d;loc+=h
    lines=[]
    weight='avg5' if len(tags)==5 else 'first2' if set(tags)==set(FIRST) else tags[0]
    config=[
      ('width',rows,'kind',['all','lost','rescued','unrescued'],['over_width','over_width_rate','return_width','return_width_rate','return_peak','return_disp','return_rel_peak','return_wider','return_pos_peak']),
      ('swap',part,'arm',['h','z'],['local_net','local_score','local_cut','remote_net','remote_score','remote_cut','innerdiff_score','innerdiff_cut','local_avg_score','local_avg_cut','remote_avg_score','remote_avg_cut']),
      ('sites',loc,'kind',['local','remote','inner','outer','e'],['rel_l','back_l','both_l','net','on_l','on_m','on_hits'])]
    for title,items,cat,show,want in config:
        d=pd.DataFrame(items)
        assert not d.duplicated([cat,'uid','tag']).any()
        save20(d,OUT/(title+'_paired.csv'))
        counts=[k for k in d if k=='n' or k.startswith('n_') or k.endswith('_n_valid')]
        if counts:save20(d.groupby([cat,'domain','tag'])[counts].sum().reset_index(),OUT/(title+'_counts.csv'))
        cols=[k for k in d if k not in [cat,'uid','domain','tag']+counts]
        raw=[k for k in cols if k.endswith(('_width','_width0','_width1','_disp'))]
        result=aggregate20(d,[cat],cols,raw)
        save20(result,OUT/(title+'_summary.csv'))
        for x in show:
            ss=result[(result[cat]==x)&(result.weight==weight)]
            lines.append(title+' '+x+'\n'+line20(ss,want))
    t=pd.DataFrame(trace)
    save20(t,OUT/'curves_by_photo.csv')
    xx=[]
    for label,tags0 in [('first2',FIRST),('check3',CHECK),('avg5',TAGS20)]:
        if not set(tags0).issubset(tags):continue
        qq=t[(t.tag.isin(tags0))&(t.n>0)].groupby(['kind','domain','uid']).mean(numeric_only=True).reset_index()
        for (method,dom),u in qq.groupby(['kind','domain']):
            for j in range(33):
                row=dict(weight=label,domain=dom,kind=method,images=len(u),offset=(j-16)/4.)
                for a in ['z_orig','h_orig','h_e']:
                    row[a]=float(u[a+'_'+str(j)].mean());row[a+'_cut']=float(u[a+'_cut'].mean())
                xx.append(row)
    if xx:save20(pd.DataFrame(xx),OUT/'mean_curves.csv')
    (OUT/'report.txt').write_text('\n'.join(lines))
    pack20(list(OUT.glob('*'))+[BASE/f for f in ['photo20.py','focused20.py','readout_notes.md','space_summary.py']],BASE,'focus'+str(len(tags)))
    print('DONE focused20',tags,len(rows),len(part),len(loc))
if __name__=='__main__':main(sys.argv[1:] or TAGS20)
