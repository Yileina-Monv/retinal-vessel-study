"""Data figures for the local report. No source names or partition markers on the charts."""
from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE.parent/'.work/scale_bc_20261217/plotcache'))
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from stats import rd,OUT,TAGS,PRIMARY,DM
for f in ['msyh.ttc','msyhbd.ttc']:
    path=Path(os.environ.get('WINDIR', ''))/'Fonts'/f
    if path.is_file():fm.fontManager.addfont(str(path))
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,
                      'axes.spines.top':False,'axes.spines.right':False,
                      'axes.spines.left':False,'axes.spines.bottom':False,'axes.grid':False,
                      'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':12,
                      'xtick.major.size':0,'ytick.major.size':0,'xtick.color':'#344457','ytick.color':'#344457',
                      'axes.labelcolor':'#324556','text.color':'#162e41','axes.titlecolor':'#162e41'})
BLUE='#2269AD';TEAL='#098176';RUST='#C1582F';GRAY='#798593';BLACK='#142F41';LIGHT='#EBF0F3'
DRY='#a17519';PURPLE='#72569a'
PAL=[BLUE,TEAL]
PLOT=HERE/'figures'
PLOT.mkdir(exist_ok=True)
def get(name):return pd.read_csv(OUT/(name+'.csv'))
def sub(data,tag,ds,series):
    a=data[(data.tag==tag)&(data.domain==ds)&(data.series==series)]
    return a.set_index('metric')
def keep(fig,name):
    fig.savefig(PLOT/(name+'.png'),dpi=150,bbox_inches='tight',pad_inches=.21,facecolor='white')
    plt.close(fig)
    print('figure',name)
def grid(ax,axis='x',v=0):
    ax.grid(axis=axis,color=LIGHT,lw=.85,zorder=-5)
    ax.set_axisbelow(True)
    if v is not None:
        (ax.axvline if axis=='x' else ax.axhline)(v,color='#8898A3',ls='--',lw=.9,zorder=1.6)
def dot(ax,y,r,col,lab=None,point='o',size=6):
    ax.errorbar(r['mean'],y,xerr=np.array([[r['mean']-r.lo],[r.hi-r['mean']]]),
                color=col,linewidth=1.6,capthick=1.2,capsize=3,marker=point,ms=size,
                mec='white',mew=.9,label=lab)
def whole():
    data=get('whole')
    fig,axes=plt.subplots(2,2,figsize=(12,8.4),gridspec_kw={'height_ratios':[1,1.12]})
    fig.subplots_adjust(hspace=.43,wspace=.22)
    tags=['I27','I28','I29','M27','M28']
    meta=rd('cohort').set_index('uid')
    for j,ds in enumerate(DM):
        a=axes[0,j]
        a.set_title(f'{ds}   ·   {74 if not j else 59} 张有细点的照片')
        bytag={}
        for i,t in enumerate(tags):
            r=sub(data,t,ds,'s1.5-s1')
            dot(a,i-.13,r.loc['D1'],TEAL,'D1 允许偏一格' if i==0 else None)
            dot(a,i+.13,r.loc['D0'],BLUE,'D0 只看中心' if i==0 else None,'s',5.5)
            d=rd('whole_'+t).query('domain == @ds').pivot(index='uid',columns='arm',values='D1').dropna()
            bytag[t]=100*(d['s1.5']-d['s1'])
        a.set_yticks(range(5),tags);a.set_ylim(4.55,-.65);a.set_xlim(-6,24)
        a.set_xticks(range(-5,25,5))
        a.set_xlabel('1.5× 相对 1× 的召回变化（百分点）')
        grid(a)
        if j==0:a.legend(ncol=2,frameon=False,bbox_to_anchor=(0,1.17),loc='lower left',borderaxespad=0)
        v=pd.DataFrame(bytag)
        a=axes[1,j];delta=v.mean(axis=1).sort_values()
        x=np.arange(len(delta))
        a.bar(x,delta,color=np.where(delta<0,RUST,TEAL),width=.78)
        grid(a,'y');a.set_ylim(-102,103);a.set_yticks([-100,-50,0,50,100])
        good=(delta>1e-6).sum();bad=(delta< -1e-6).sum()
        a.set_title(f'五份权重的逐图均值   ·   {good} 升   {len(delta)-good-bad} 平   {bad} 降',fontsize=12)
        a.set_xlabel('每根柱是一张图，按 D1 变化排序')
        a.set_xticks([]);a.set_ylabel('D1 变化（百分点）' if j==0 else '')
    keep(fig,'whole')

def probe():
    df=get('probe');rr=get('readout')
    order=['rgb','E0_conv','E0_relu','E0','P0','E1','P1','E2','P2','E3','P3','B','U3','D3','U2','D2','U1','D1','U0','D0','logit']
    ticks=['RGB','卷积1','ReLU1']+order[3:-1]+['输出']
    xx=np.arange(len(order))
    fig,axes=plt.subplots(2,2,figsize=(15,9.6),sharex=True)
    fig.subplots_adjust(wspace=.12,hspace=.28)
    for j,ds in enumerate(DM):
        for i,(tbl,k,label) in enumerate([(df,'cross_both','目标排在近邻背景前的比例'),(rr,'cross_direct_D1','整圈同预算 D1')]):
            ax=axes[i,j]
            grid(ax,'y')
            ax.axvspan(7.55,9.45,color='#edf5ef',zorder=-3)
            ax.axvspan(12.55,15.45,color='#eff4fc',zorder=-3)
            for u,t in enumerate(PRIMARY):
                g=sub(tbl,t,ds,k).loc[order]
                ax.plot(xx,g['mean'],color=PAL[u],marker='os'[u],ms=5,lw=2,label=t)
            if i==0:
                v=np.array([sub(tbl,t,ds,k).loc[order,'mean'] for t in ['R1','R2','R3']]).mean(0)
                ax.plot(xx,v,color=GRAY,lw=1.4,ls='--',label='三次随机初始化均值')
            ax.set_title(ds+'   ·   '+label,fontsize=12)
            ax.set_xticks(xx,ticks,rotation=60,ha='right')
            if j==0:ax.set_ylabel('1.5× 减 1×（百分点）')
            ax.set_xlim(-.35,len(order)-.65)
            if i==0 and j==0:ax.legend(loc='lower left',bbox_to_anchor=(0,1.13),ncol=3,frameon=False)
    for row in axes:
        low=min(a.get_ylim()[0] for a in row);high=max(a.get_ylim()[1] for a in row)
        for a in row:
            a.set_ylim(low,high)
            for line in a.lines:
                y=np.array(line.get_ydata())
                assert y.min()>=low and y.max()<=high
    keep(fig,'probe')

def shape():
    r=get('shape')
    r=r[r.unit=='logit']
    names=['thin','length','width','both','widefield']
    labels=['局部横向 ×2/3','局部沿走向 ×1.5','局部横向 ×1.5','局部双向 ×1.5','整块中心放大 ×1.5']
    fig,axes=plt.subplots(2,2,figsize=(12,8.6),sharex=True,sharey=True)
    fig.subplots_adjust(wspace=.08,hspace=.22)
    for j,ds in enumerate(DM):
        for i,t in enumerate(PRIMARY):
            ax=axes[i,j]
            ax.set_title(ds+'   ·   '+t)
            data=sub(r,t,ds,'near')
            for ii,k in enumerate(names):
                for d,(s,lab,col) in enumerate([('t','血管中心',BLUE),('b','配对背景',RUST),('gap','两者之差',TEAL)]):
                    dot(ax,ii+(d-1)*.21,data.loc[k+'_'+s],col,lab if ii==0 else None,'osD'[d],5.5)
            ax.set_ylim(len(names)-.55,-.65);ax.set_yticks(range(len(names)),labels)
            grid(ax)
            if i==1:ax.set_xlabel('相对未改变图像的 logit 变化')
            if not i+j:ax.legend(frameon=False,ncol=3,bbox_to_anchor=(-.05,1.12),loc='lower left')
    keep(fig,'shape')

def rank():
    a=get('profiles');b=get('rank')
    fig,axes=plt.subplots(2,2,figsize=(12.3,8.3),gridspec_kw={'height_ratios':[1,1.1]})
    fig.subplots_adjust(wspace=.30,hspace=.44)
    x=np.arange(0,5.01,.5)
    for j,ds in enumerate(DM):
        ax=axes[0,j];ax.set_title(ds+'   ·   垂直血管方向的整图预测')
        grid(ax,'y',None)
        for i,t in enumerate(PRIMARY):
            v=sub(a,t,ds,'near').loc[['abs_'+str(k) for k in x]]
            ax.plot(x,v.right,color=PAL[i],ls='--',marker='os'[i],markersize=4,label=t+'  1×',lw=1.4)
            ax.plot(x,v.left,color=PAL[i],marker='os'[i],markersize=4,label=t+'  1.5×',lw=2.2)
        ax.set_ylim(0,55);ax.set_xlim(-.12,5.05);ax.set_xlabel('距参考中心线的距离（参考格，左右取平均）')
        if not j:ax.set_ylabel('预测概率（%）')
        ax.legend(ncol=2,frameon=False,fontsize=9.5)
        ax=axes[1,j];grid(ax)
        ax.set_title(ds+'   ·   血管排在背景前的比例变化')
        names=['bulk_auc','pAUC3','pAUC3peak']
        for i,t in enumerate(PRIMARY):
            g=sub(b,t,ds,'whole')
            for k,key in enumerate(names):
                dot(ax,k+(i-.5)*.28,g.loc[key],PAL[i],t if not k else None,'os'[i])
        ax.set_xlim(-4.5,17);ax.set_xticks([-4,0,4,8,12,16])
        ax.set_yticks(range(3),['中心对其余\n97% 背景','中心对最高\n3% 背景','邻近峰值对\n最高 3% 背景'],fontsize=10)
        ax.set_xlabel('1.5× 减 1×（百分点）')
        ax.set_ylim(2.53,-.62)
        ax.legend(ncol=2,loc='upper right',frameon=False,fontsize=10)
    keep(fig,'rank')

def overview():
    a=get('contrast')
    fig,axes=plt.subplots(1,2,figsize=(14,2.5))
    fig.subplots_adjust(wspace=.19)
    for j,ds in enumerate(DM):
        ax=axes[j];grid(ax,'x')
        for i,tag in enumerate(PRIMARY):
            m=sub(a,tag,ds,'gap')
            for d,(key,desc,col) in enumerate([('original','原照片',BLUE),('erase_g','只减弱绿通道',RUST),('erase_rb','只减弱红蓝通道',TEAL)]):
                dot(ax,i+(d-1)*.22,m.loc[key],col,desc if i==0 else None,'osD'[d],6)
        ax.set_yticks([0,1],['I27','M27']);ax.set_ylim(1.4,-.4)
        ax.set_xticks([-.5,0,.5,1,1.5,2]);ax.set_xlim(-1,2.4)
        ax.set_title(ds,fontsize=14,pad=5)
        if j==0:ax.legend(loc='lower left',frameon=False,ncol=3,bbox_to_anchor=(.12,1.0),fontsize=11)
    keep(fig,'overview')

def unet():
    fig,ax=plt.subplots(figsize=(13,3.75))
    ax.axis('off');ax.set_xlim(-1.55,10.82);ax.set_ylim(-4.85,.70)
    def arrow(x0,y0,x1,y1,c=GRAY,lw=1.55):
        ax.annotate('',(x1,y1),(x0,y0),arrowprops=dict(arrowstyle='-|>',lw=lw,color=c,mutation_scale=13))
    def box(x,y,label,col):
        ax.text(x,y,label,ha='center',va='center',weight='bold',size=12.5,color=col,
            bbox=dict(boxstyle='round,pad=.28',facecolor='white',edgecolor=col,lw=1.5))
    for i in range(4):
        x=i+0.8;xx=9.2-i;y=-i
        c=TEAL if i==3 else BLUE
        box(x,y,f'E{i}   {32*2**i}',c)
        box(xx,y,f'D{i}   {32*2**i}',c)
        arrow(x+.53,y,xx-.55,y,c,2.5 if i==3 else 1.2)
        end=5. if i==3 else x+1
        arrow(x+.18,y-.28,end-.21,y-.72,BLACK)
        arrow(10-end+.21,y-.72,xx-.17,y-.28,BLACK)
        ax.text(x+.13,y-.62,f'P{i}',size=11,ha='right',color=GRAY)
        ax.text(xx-.13,y-.62,f'U{i}',size=11,ha='left',color=GRAY)
        ax.text(5,y,f'{416//(2**i)} / {624//(2**i)}',size=11,va='center',ha='center',color=c,
                                  bbox=dict(facecolor='white',edgecolor='none',pad=2))
    box(5,-4,'B   512',BLACK)
    ax.text(5,-4.61,'26 / 39',ha='center',size=11,color=BLACK)
    ax.text(-1.48,0,'RGB',weight='bold',va='center',color=BLACK,size=13)
    arrow(-.94,0,.23,0,BLACK)
    arrow(9.74,0,10.24,0,BLACK)
    ax.text(10.67,0,'输出',ha='center',va='center',weight='bold',size=13)
    ax.text(.05,-2.66,'编码器',weight='bold',color=BLUE,ha='center',size=13)
    ax.text(.05,-3.19,'P 是池化后的位置',ha='center',color=GRAY,size=11)
    ax.text(9.70,-2.66,'解码器',weight='bold',color=BLUE,ha='center',size=13)
    ax.text(9.70,-3.19,'U 是上采样后的位置',ha='center',color=GRAY,size=11)
    keep(fig,'unet')

def stripe():
    a=get('stripe')
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.95),sharey=True)
    fig.subplots_adjust(wspace=.1)
    widths=[.8,1.2,1.8,2.7,4.05,6.075,9.1125]
    x=np.arange(len(widths))
    for j,ds in enumerate(DM):
        ax=axes[j]
        for tag,col in zip(PRIMARY,PAL):
            for c,ls in [(.12,'-'),(.26,'--')]:
                data=sub(a,tag,ds,'dz_'+str(c)).loc[[f'w{w:g}_s1' for w in widths]]
                ax.plot(x,data['mean'],ls,color=col,marker='o' if c==.12 else '^',ms=5.5,
                        lw=1.9,label=tag+'   '+str(int(c*100))+'%')
                ax.fill_between(x,data.lo,data.hi,color=col,alpha=.085,linewidth=0)
        ax.set_title(ds+'   ·   '+str([81,198][j])+' 张底图')
        ax.set_xticks(x,['0.8','1.2','1.8','2.7','4.05','6.08','9.11'])
        ax.set_ylim(0,11.35);ax.set_yticks(np.arange(0,11,2))
        grid(ax,'y',None)
        ax.set_xlabel('送入网络的线宽（像素，按倍数递增）',labelpad=8)
    axes[0].set_ylabel('加线后中心打分的增加值（logit）',labelpad=10)
    axes[1].legend(frameon=False,loc='lower right',ncol=2,fontsize=10.8,columnspacing=1.45)
    keep(fig,'stripe')

def color():
    a=get('contrast')
    fig,axes=plt.subplots(1,2,figsize=(12.2,5.9))
    fig.subplots_adjust(wspace=.14)
    terms=['erase','half','original','boost','erase_g','erase_rb','rotated','offsite','blur']
    labels=['去掉局部残差','保留一半','原图','增至 1.5 倍','只去掉绿色','只去掉红蓝','方向转 90° 后操作','移到配对背景操作','局部各向同性模糊']
    for j,ds in enumerate(DM):
        ax=axes[j]
        for y in (3.5,5.5):ax.axhline(y,color='#CDD8DC',lw=.9)
        for k,t in enumerate(PRIMARY):
            b=sub(a,t,ds,'gap')
            for i,key in enumerate(terms):dot(ax,i+[-.14,.14][k],b.loc[key],PAL[k],t if i==0 else None,['o','s'][k])
        ax.set_yticks(range(len(terms)),labels if j==0 else ['']*len(terms));ax.set_ylim(8.6,-.6)
        ax.set_xlim(-1.4,2.85);ax.set_xticks([-1,0,1,2])
        ax.set_title(ds+'    ·    '+['659','179'][j]+' 个位置')
        ax.set_xlabel('放大后中心与配对背景的分差增量（logit）',labelpad=9)
        grid(ax)
    axes[0].legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1.015),borderaxespad=0)
    keep(fig,'color')

def density():
    data=get('density')
    fig,axes=plt.subplots(1,3,figsize=(13.8,5.1),sharey=True)
    fig.subplots_adjust(wspace=.10)
    for j,(ds,area,cap) in enumerate([('IDRiD','all','IDRiD    ·    74 张'),
                                      ('MAPLES','sparse','MAPLES 较疏    ·    24 张'),
                                      ('MAPLES','dense','MAPLES 较密    ·    35 张')]):
        ax=axes[j];ax.set_title(cap,fontsize=12.9)
        for tag,col in zip(PRIMARY,PAL):
            a=sub(data,tag,ds,'D1_'+area)
            for origin,code in [('orig','原图'),('low','先降采样')]:
                sizes=[256,384,576,864] if origin=='low' else [384,576,864]
                s=a.loc[['level_'+origin+str(k) for k in sizes]]
                x=np.arange(4-len(s),4)
                ax.plot(x,s['mean'],color=col,ls='--' if origin=='low' else '-',lw=2,ms=6,
                        mec=col,mfc='white' if origin=='low' else col,marker='s' if origin=='low' else 'o',label=tag+'   '+code)
        ax.set_xticks([0,1,2,3],['2/3','1','1.5','2.25'])
        ax.set_ylim(15,79)
        ax.set_yticks(range(20,80,10))
        ax.set_xlabel('计算倍率（以原图为基准）',labelpad=8)
        grid(ax,'y',None)
    axes[0].set_ylabel('同视野、同预算 D1（%）',labelpad=8)
    axes[0].legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0,1.115),columnspacing=1.4)
    keep(fig,'density')

def routes():
    df=get('paths')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    fig.subplots_adjust(wspace=.15)
    for j,ds in enumerate(DM):
        ax=axes[j]
        for i,tag in enumerate(PRIMARY):
            b=sub(df,tag,ds,'whole')
            for q,path in enumerate(['E0','E1','E2','E3','B']):
                dot(ax,q+[-.14,.14][i],b.loc[path+'_gap'],PAL[i],tag if not q else None,point=['o','s'][i],size=7)
        ax.set_xlim(-.4,1.83);ax.set_xticks([-.25,0,.25,.5,.75,1,1.25,1.5,1.75])
        ax.set_yticks(range(5),['E0','E1','E2','E3','瓶颈 B'] if j==0 else ['']*5)
        ax.set_ylim(4.55,-.6);grid(ax)
        ax.set_xlabel('分差增量中的路径贡献（logit）',labelpad=9)
        ax.set_title(ds)
    axes[0].legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1.015),frameon=False)
    keep(fig,'routes')

def stimulus():
    from common import model,norm,rgb,NORM,cohort,torch,up,table
    from real import patches,read_center
    from contrast import residual
    from matplotlib.patches import Circle
    from torch.nn.functional import grid_sample
    m=model('I27','cpu')
    examples=rd('examples').query('domain=="MAPLES"').sort_values('direction',ascending=False)
    s=rd('sites_near')
    ref=rd('contrast_I27')
    meta={r['uid']:r for r in cohort()}
    fig,axes=plt.subplots(4,5,figsize=(13,10.4))
    fig.subplots_adjust(wspace=.055,hspace=.25)
    err=[];rows=[]
    colors=LinearSegmentedColormap.from_list('vessel',['#081B36','#0A4A74','#229384','#FFE788'])
    names=['绿色通道','绿色变化量','原尺度输出','1.5× 输出','放大引起的变化']
    for j,p in enumerate(examples.itertuples()):
        li=s[s.uid==p.uid]
        w=li.loc[((li.x-p.x)**2+(li.y-p.y)**2).idxmin()]
        assert max(abs(w.x-p.x),abs(w.y-p.y))<=1
        px=meta[p.uid]['scale_px']
        t,c,v=patches(norm(rgb(p.uid),'cpu'),[w.to_dict()])
        b=c+t.new_tensor([[w.bx-w.cx,w.by-w.cy]])
        g=residual(t,c,v,px)*t.new_tensor([0.,1.,0.])[None,:,None,None]
        pts=torch.linspace(-12,12,177)
        xy=torch.stack(torch.meshgrid(pts,pts,indexing='xy'),-1)*px+c
        def sample(t):
            z=grid_sample(t,2*(xy+.5)[None]/192-1,align_corners=False)
            return z.detach().numpy()[0,0]
        low,high=np.percentile(sample(t[:,1:2]),[1,99])
        for k,(arm,y) in enumerate([('original',t),('erase_g',t-g)]):
            images=[sample(y[:,1:2]),sample((y-t)[:,1:2])*NORM['std'][1]*255]
            values=[]
            for scale,gkey in [(1.,'n'),(1.5,'z')]:
                with torch.inference_mode():
                    z=m(up(y,scale))
                    ctr=float(read_center(z,(c+.5)*scale-.5))
                    flank=float(read_center(z,(b+.5)*scale-.5))
                    images.append(sample(z.sigmoid()))
                row=ref[(ref.uid==p.uid)&(ref.site==w.site)&(ref.arm==arm)&(ref.scale==gkey)].iloc[0]
                err.extend([abs(row.target-ctr),abs(row.background-flank)])
                values.append(row.pt)
                rows.append(dict(uid=p.uid,domain=p.domain,tag='I27',site=int(w.site),arm=arm,scale=gkey,
                                 cpu_center=ctr,cpu_bg=flank,amp_center=row.target,amp_bg=row.background,
                                 amp_p=row.pt,direction=p.direction))
            images.append(images[3]-images[2])
            labels=['局部对比度拉伸','±12 个灰度级',f'中心 {values[0]:.3f}',f'中心 {values[1]:.3f}',
                   f'中心 {values[1]-values[0]:+.3f}']
            colorspec=[('gray',low,high),('RdBu_r',-12,12),(colors,0,1),(colors,0,1),('RdBu_r',-1,1)]
            for i,(img,(color,vmin,vmax)) in enumerate(zip(images,colorspec)):
                ax=axes[2*j+k,i]
                ax.imshow(img,extent=(-12,12,12,-12),cmap=color,vmin=vmin,vmax=vmax,interpolation='nearest')
                ax.set_xticks([]);ax.set_yticks([])
                if i in [0,2,3,4]:
                    ax.add_patch(Circle((0,0),1.15,fill=False,lw=1.25,edgecolor='#FA7526'))
                if i>1 or i==1:
                    ax.set_xlabel(labels[i],color=TEAL if i==4 and values[1]>values[0] else BLACK,labelpad=3.3)
                if j+k==0:ax.set_title(names[i],loc='center')
                if i==0:ax.set_ylabel(['找回','丢失'][j]+'    '+['原图','替换绿色'][k],labelpad=8,fontweight='bold')
    assert max(err)<.1,max(err)
    table(HERE/'data/stimulus.csv',rows)
    print('stimulus CPU vs CUDA, max abs',max(err))
    keep(fig,'stimulus')

def pool_profile():
    a=get('pooling')
    stages=['rgb','E0_conv','E0_relu','E0','P0','E1','P1','E2','P2','E3','P3','B','U3','D3','U2','D2','U1','D1','U0','D0','logit']
    ticks=['输入','首卷积','首激活']+stages[3:-1]+['输出']
    ix=np.arange(len(stages))
    fig,axes=plt.subplots(2,1,figsize=(13.5,6.2),sharex=True,sharey=True)
    fig.subplots_adjust(hspace=.29)
    for ax,ds in zip(axes,DM):
        for j in [4,6,8,10]:ax.axvspan(j-.43,j+.43,color='#EDF3F7',zorder=-1)
        for tag,col,shape in zip(PRIMARY,[BLUE,TEAL],['o','s']):
            v=sub(a,tag,ds,'rms').loc[stages]
            ax.plot(ix,v.zoom_ratio,color=col,lw=2.1,marker=shape,markersize=5.5,
                    markeredgewidth=.6,markeredgecolor='white',label=tag)
            ax.fill_between(ix,v.ratio_lo.values,v.ratio_hi.values,color=col,alpha=.12,linewidth=0)
        ax.set_title(ds,fontsize=12,pad=6)
        ax.set_ylabel('放大 / 原尺度',fontsize=11)
        ax.axhline(1,color='#465565',linestyle='--',lw=1,zorder=1)
        ax.grid(axis='y',color=LIGHT,zorder=0)
        ax.set_xlim(-.4,len(ix)-.6);ax.set_xticks(ix,ticks,fontsize=10)
        ax.tick_params(labelbottom=True)
    axes[0].legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1.),borderaxespad=0)
    keep(fig,'pool_profile')

def green_state():
    """Local green residual experiment: do activation norms match the actual score?"""
    from common import model,norm,rgb,cohort,torch,up,table,F
    from real import patches,read_center
    from contrast import residual
    from paired import collect,tail
    from matplotlib.patches import Circle
    m=model('I27','cpu')
    meta={u['uid']:u for u in cohort()}
    s=rd('sites_near');ref=rd('stimulus')
    ex=ref.query('arm=="original" and scale=="n"').sort_values('direction',ascending=False)
    assert len(ex)==2
    images=[];rows=[]
    # E1 and E3 are indexed in their own native cells. Use nearest-cell display only.
    with torch.inference_mode():
        for r in ex.itertuples():
            u=s[(s.uid==r.uid)&(s.site==r.site)].iloc[0].to_dict()
            t,c,v=patches(norm(rgb(r.uid),'cpu'),[u])
            px=meta[r.uid]['scale_px']
            erased=t-residual(t,c,v,px)*t.new_tensor([0.,1.,0.])[None,:,None,None]
            coords=torch.linspace(-19,19,191)
            xy=torch.stack(torch.meshgrid(coords,coords,indexing='xy'),-1)*px+c
            grid=2*(xy+.5)[None]/192-1
            for gkey,factor in [('n',1.),('z',1.5)]:
                er,org=[collect(m,up(q,factor)) for q in (erased,t)]
                pack=[];rec=dict(tag='I27',uid=r.uid,domain=r.domain,site=r.site,direction=r.direction,scale=gkey)
                for key in ['E1','E3']:
                    d=(org[key]-er[key]).square().mean(1,keepdim=True).sqrt()
                    h=F.grid_sample(d,grid,mode='nearest',align_corners=False)[0,0].numpy()
                    rec[key]=float(h.max());pack.append(h)
                for code in [0,8,10,23,31]:
                    inputs={k:(org if code&(1<<j) else er)[k] for j,k in enumerate(['E0','E1','E2','E3','B'])}
                    z=tail(m,inputs,'B')
                    if code in (0,31):assert torch.equal(z,(org if code else er)['logit'])
                    ctr=(c+.5)*factor-.5
                    rec['p'+str(code)]=float(read_center(z.sigmoid(),ctr))
                    rec['logit'+str(code)]=float(read_center(z,ctr))
                    if code!=0:pack.append(F.grid_sample(z.sigmoid(),grid,align_corners=False)[0,0].numpy())
                for code,key in [(31,'original'),(0,'erase_g')]:
                    old=ref[(ref.uid==r.uid)&(ref.scale==gkey)&(ref.arm==key)].iloc[0]
                    assert abs(rec['logit'+str(code)]-old.cpu_center)<1e-5
                rows.append(rec);images.append(pack)
    table(HERE/'data/green_state.csv',rows)
    fig,axes=plt.subplots(4,6,figsize=(14.5,10.45))
    fig.subplots_adjust(wspace=.075,hspace=.29)
    colors=LinearSegmentedColormap.from_list('vessel',['#081B36','#0A4A74','#229384','#FFE788'])
    titles=['E1 激活变化','E3 激活变化','只接回 E3','接回 E1 和 E3','只撤回 E3','完整原图']
    keys=['E1','E3','p8','p10','p23','p31']
    for i,row in enumerate(rows):
        for j,key in enumerate(keys):
            ax=axes[i,j]
            peak=max(r[key] for r in rows) if j<2 else 1.
            ax.imshow(images[i][j],cmap='magma' if j<2 else colors,vmin=0,vmax=peak,interpolation='nearest',
                      extent=(-19,19,19,-19))
            ax.add_patch(Circle((0,0),1.55,edgecolor='#FF7636',lw=1.25,fill=False))
            ax.set_xticks([]);ax.set_yticks([])
            if not i:ax.set_title(titles[j],loc='center',fontsize=12.3)
            if not j:ax.set_ylabel(('找回' if row['direction']>0 else '丢失')+'  '+('1×' if i%2==0 else '1.5×'),weight='bold')
            ax.set_xlabel(('峰值 ' if j<2 else '中心 ')+f'{row[key]:.3f}',labelpad=3.5)
    keep(fig,'green_state')

def rescue():
    data=get('case_link')
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.3))
    fig.subplots_adjust(wspace=.12)
    order=['original_score','change_E1','change_P2','change_E3','change_B','change_D2','change_D0','change_logit']
    labels=['该模型原整图得分','另一模型 E1 变化','P2 变化','E3 变化','瓶颈变化','解码 D2 变化','解码 D0 变化','输出变化']
    for j,ds in enumerate(DM):
        ax=axes[j]
        for i,(out,t) in enumerate(zip(PRIMARY,PRIMARY[::-1])):
            a=sub(data,t,ds,out+'_miss_all')
            for q,k in enumerate(order):
                dot(ax,q+[-.14,.14][i],a.loc[k],PAL[i],'找回与否看 '+out if q==0 else None,['o','s'][i])
        grid(ax,v=50)
        ax.set_xticks([20,30,40,50,60,70,80,90,100]);ax.set_xlim(15,101);ax.set_ylim(len(order)-.5,-.65)
        ax.set_yticks(range(len(order)),labels if j==0 else ['']*len(labels))
        ax.set_title(ds+'   ·   '+['55 / 51','19 / 14'][j]+' 张可配对')
        ax.set_xlabel('同图内，将找回点排在仍漏点之前的比例（%）',labelpad=8)
        ax.axhline(.5,color='#d2dde3')
    axes[0].legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0,1.1))
    keep(fig,'rescue')

def signal():
    data=get('signal')
    labels=['原图','只填平绿色','只填平红蓝','三个通道都填平','同一残差放到 R','同一残差放到 G','同一残差放到 B','方向转 90° 后处理','在配对背景处理']
    keys=['original','erase_g','erase_rb','erase','std_r','std_g','std_b','rotated','offsite']
    fig,axes=plt.subplots(1,2,figsize=(12.3,5.6))
    fig.subplots_adjust(wspace=.12)
    for j,ds in enumerate(DM):
        ax=axes[j]
        for y in (3.5,6.5):ax.axhline(y,color='#CDD8DC',lw=.9)
        for k,t in enumerate(PRIMARY):
            a=sub(data,t,ds,'site_D1')
            for i,key in enumerate(keys):
                dot(ax,i+[-.14,.14][k],a.loc[key],PAL[k],t if i==0 else None,['o','s'][k])
        ax.set_yticks(range(len(keys)),labels if j==0 else ['']*len(labels));ax.set_ylim(8.6,-.6)
        ax.set_title(ds+'   ·   '+['72','55'][j]+' 张照片')
        ax.set_xlabel('被操作位置的 D1 变化（百分点）',labelpad=9)
        grid(ax)
    lims=[a.get_xlim() for a in axes]
    for a in axes:a.set_xlim(min(p[0] for p in lims),max(p[1] for p in lims))
    axes[0].legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1.02),borderaxespad=0)
    keep(fig,'signal')

def pitch_diagram():
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(1,2,figsize=(12,3.55))
    fig.subplots_adjust(wspace=.10)
    x,y=np.meshgrid(np.arange(-5,6),np.arange(-5,6))
    for i,(step,k,color) in enumerate([(3,'1×',BLUE),(2,'1.5×',TEAL)]):
        ax=axes[i]
        ax.set_xlim(-5.7,13.7);ax.set_ylim(-5.6,5.6);ax.set_aspect('equal');ax.axis('off')
        ax.scatter(x,y,s=12,fc='#C0CCD2',edgecolor='none',zorder=0)
        for m in [-step,0,step]:
            ax.plot([-step,step],[m,m],color=color,lw=1.2,alpha=.65)
            ax.plot([m,m],[-step,step],color=color,lw=1.2,alpha=.65)
            ax.scatter([-step,0,step],[m]*3,s=54,color=color,zorder=3)
        ax.scatter([0],[0],s=91,color=RUST,ec='white',linewidth=1.3,zorder=4)
        ax.add_patch(Rectangle((-5.5,-5.5),11,11,fc='none',ec='#d6e3e7'))
        ax.text(6.7,3,k+' 间距',color=color,weight='bold',fontsize=15)
        for h,v in zip([1.,-.6,-2.2,-3.8],['每轴隔 '+str(step)+' 格',str(step*step)+' 个相位组',
                '每组边长 '+str(1152//step),'共 1,327,104 点']):
            ax.text(6.7,h,v,fontsize=11.3)
    keep(fig,'pitch_diagram')

def delivered():
    a=get('delivery')
    focused=('other' in a.metric.values)
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.7));fig.subplots_adjust(wspace=.12)
    keys=['E1','E3','other'] if focused else ['E0','E1','E2','E3','B']
    for j,ds in enumerate(DM):
        ax=axes[j]
        for k,t in enumerate(PRIMARY):
            v=sub(a,t,ds,'site_D1_delta')
            for i,key in enumerate(keys):
                dot(ax,i+[-.14,.14][k],v.loc[key],PAL[k],t if i==0 else None,['o','s'][k])
        ax.set_yticks(range(len(keys)),(['E1','E3','其余三路'] if focused else ['E0','E1','E2','E3','瓶颈 B']) if j==0 else ['']*len(keys))
        ax.set_ylim(len(keys)-.4,-.6)
        ax.set_title(ds)
        ax.set_xlabel('恢复绿色残差后，放大收益的变化（百分点）',labelpad=8)
        grid(ax)
    lims=[a.get_xlim() for a in axes]
    for a in axes:a.set_xlim(min(p[0] for p in lims),max(p[1] for p in lims))
    axes[0].legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1.02),borderaxespad=0)
    keep(fig,'delivered')

def sensitivity():
    a=get('sensitivity')
    fig,axes=plt.subplots(2,2,figsize=(12.2,7.0),sharex=True,sharey=True)
    fig.subplots_adjust(hspace=.34,wspace=.105)
    d=np.arange(13)
    for j,ds in enumerate(DM):
        for i,tag in enumerate(PRIMARY):
            ax=axes[i,j]
            for scale,col in zip(['1','1.5','2.25'],[BLUE,TEAL,RUST]):
                def row(k):
                    return sub(a,tag,ds,'clean_'+k).loc['s'+scale]
                vals=pd.DataFrame([row('at'+str(q)) for q in d])
                ax.plot(d,vals['mean'],color=col,lw=2.1,label=scale+'×')
                ax.fill_between(d,vals.lo,vals.hi,color=col,linewidth=0,alpha=.1)
                ax.scatter([0,3],[row('fd_at'+str(q))['mean'] for q in [0,3]],color=col,
                           s=35,edgecolor='white',linewidth=.6,zorder=5)
            grid(ax,'y')
            ax.set_xlim(-.35,12.1)
            ax.set_title(tag+'   ·   '+ds)
            if i:ax.set_xlabel('暗线离开中心的横向距离（原图像素）')
            if not j:ax.set_ylabel('中心分数的变化率\n（logit / 灰度级）')
    axes[0,0].legend(frameon=False,ncol=3,bbox_to_anchor=(1,1.04),loc='lower right',borderaxespad=0)
    keep(fig,'sensitivity')

def surface():
    import matplotlib.colors as colors
    fig,axes=plt.subplots(2,2,figsize=(13.4,7.65),sharex=True,sharey=True)
    fig.subplots_adjust(wspace=.11,hspace=.23,right=.89)
    palette=LinearSegmentedColormap.from_list('dual',['#974528','#e8a684','#f9f8f4','#7bcac2','#00665e'])
    for j,tag in enumerate(PRIMARY):
        df=rd('measured_'+tag)
        for i,ds in enumerate(DM):
            ax=axes[j,i]
            m=df[(df.domain==ds)&(df.arm=='painted')].groupby(['contrast','width','scale']).dz.mean().unstack()
            v=(m[1.5]-m[1.]).unstack()
            im=ax.imshow(v,aspect='auto',cmap=palette,vmin=-4.5,vmax=4.5)
            ax.set_yticks(range(6),[f'{round(k*100)}%' for k in v.index])
            ax.set_xticks(range(7),[f'{k:g}' for k in v.columns])
            ax.set_title(tag+'   ·   '+ds,pad=7,fontsize=12)
            if i==0:ax.set_ylabel('峰值对比度')
            if j:ax.set_xlabel('原图线宽（像素）')
            for (iy,ix),u in np.ndenumerate(v.to_numpy()):
                ax.text(ix,iy,f'{u:+.1f}' if abs(u)>=.05 else '0.0',
                         ha='center',va='center',fontsize=10.5,color='white' if abs(u)>=3.4 else BLACK)
    cax=fig.add_axes([.916,.174,.014,.63])
    cb=fig.colorbar(im,cax=cax,ticks=[-4,-2,0,2,4])
    cb.set_label('线条响应增量（logit）')
    cb.outline.set_visible(False)
    keep(fig,'surface')

if __name__=='__main__':
    for item in sys.argv[1:] or ['whole','probe','shape','rank','overview','unet','stripe','color','density','routes','stimulus','rescue','signal','pitch_diagram','delivered','surface','green_state','pool_profile']:globals()[item]()
