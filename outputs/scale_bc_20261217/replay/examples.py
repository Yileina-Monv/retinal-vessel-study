"""Display examples chosen by local concentrations of score-dependent gains and losses."""
from figures import *
from common import Ref,cohort,rgb,table,DATA
from precision import exactpath
from scipy.spatial import cKDTree
import cv2
from matplotlib.patches import Circle
def selected():
    a=rd('points_I27')
    rows=[]
    # Outcome-selected illustrations only. Require a visible direction of change under either cutoff.
    for ds in DM:
        for direction in [1,-1]:
            g=a[(a.domain==ds)&(a.n>=5)&(a.dz-a.dn==direction)].copy()
            g=g[((g.zpeak>g.tn)&(g.npeak<=g.tz)) if direction==1 else ((g.npeak>g.tz)&(g.zpeak<=g.tn))]
            candidates=[]
            for uid,t in g.groupby('uid'):
                xy=t[['x','y']].values
                adjacent=cKDTree(xy).query_ball_point(xy,r=11,return_length=True)
                for near,site in zip(adjacent,t.itertuples()):
                    v=abs(site.npeak-site.zpeak)
                    candidates.append((near,v,site))
            near,score,r=max(candidates,key=lambda a:a[:2])
            rows.append(dict(uid=r.uid,domain=ds,y=r.y,x=r.x,direction=direction,
                        within11=int(near),n=r.n,npeak=r.npeak,zpeak=r.zpeak,tn=r.tn,tz=r.tz))
    table(DATA/'examples.csv',rows)
    return rows

def draw():
    rows=selected()
    meta={r['uid']:r for r in cohort()}
    fig,axes=plt.subplots(len(rows),5,figsize=(13,10.3),gridspec_kw={'width_ratios':[1,1,1,1,1.2]})
    fig.subplots_adjust(hspace=.16,wspace=.08)
    cmap=LinearSegmentedColormap.from_list('score',['#0d2038','#136672','#2db9aa','#FFF0A6'])
    for i,p in enumerate(rows):
        uid=p['uid'];r=Ref(meta[uid])
        tr=21
        yc,xc=int(p['y']),int(p['x'])
        rs=np.s_[yc-tr:yc+tr+1,xc-tr:xc+tr+1]
        photo=r.remap(rgb(uid))[rs]
        truth=np.full(photo.shape,[13,32,56],dtype='uint8')
        truth[r.ring[rs]]=[38,65,82]
        truth[r.v[rs]]=[212,227,235]
        truth[r.he[rs]]=[165,56,69]
        truth[r.near[rs]]=[255,201,69]
        axes[i,0].imshow(photo,interpolation='nearest')
        axes[i,1].imshow(truth,interpolation='nearest')
        with np.load(exactpath('I27',uid)) as z:
            for j,(arm,cut) in enumerate([('s1',p['tn']),('s1.5',p['tz'])]):
                v=z[arm][rs]
                ax=axes[i,2+j]
                ax.imshow(v,vmin=0,vmax=1,cmap=cmap,interpolation='nearest')
                if v.min()<cut<v.max():ax.contour(v,levels=[cut],colors='white',linewidths=.55)
        for j,ax in enumerate(axes[i,:4]):
            ax.set_xticks([]);ax.set_yticks([])
            ax.add_patch(Circle((tr,tr),3.6,edgecolor='#f86957' if j!=0 else '#ffda66',lw=1.4,facecolor='none'))
        word='找回' if p['direction']==1 else '丢失'
        axes[i,0].set_ylabel(p['domain']+'  '+word,fontsize=11,weight='bold',color=TEAL if p['direction']==1 else RUST)
        ax=axes[i,4];ax.set_axis_off()
        ax.text(.03,.85,'局部峰值     图内界值',fontsize=10,color=GRAY,transform=ax.transAxes)
        for j,(rowname,v,t) in enumerate([('1×',p['npeak'],p['tn']),('1.5×',p['zpeak'],p['tz'])]):
            h=.63-.29*j
            ax.text(.03,h,f'{v:.3f}  '+('>' if v>t else '≤')+f'  {t:.3f}',transform=ax.transAxes,color=TEAL if v>t else RUST,fontsize=12,weight='bold')
            ax.text(.03,h-.115,rowname+('   命中' if v>t else '   漏检'),transform=ax.transAxes,fontsize=9)
        ax.text(.03,.035,uid,fontsize=9,transform=ax.transAxes,color=GRAY)
    for a,name in zip(axes[0],['原彩照','参考标注','1× 概率','1.5× 概率','圈内中心点的 D1']):
        a.set_title(name,fontsize=12,loc='center')
    keep(fig,'examples')
if __name__=='__main__':draw()
