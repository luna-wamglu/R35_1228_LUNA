import numpy as np, json, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
D=Path(__file__).resolve().parent
R=D/'results'
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():
    fontManager.addfont(str(font))
    plt.rcParams['font.family']=['DejaVu Sans',FontProperties(fname=str(font)).get_name()]
navy='#142D43';orange='#B54A2D';green='#06786D'
plt.rcParams.update({'axes.titlelocation':'left','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10.5,'axes.titlecolor':navy,'text.color':navy,'axes.titlepad':10,'axes.labelcolor':navy,'xtick.color':'#345266','ytick.color':'#345266'})
fig,ax=plt.subplots(2,3,figsize=(12,8.4),gridspec_kw={'width_ratios':[1,1,1.15]})
fig.subplots_adjust(left=.064,right=.968,top=.835,bottom=.14,hspace=.44,wspace=.25)
fig.text(.064,.937,'高偏转透镜  /  柱顶 +532 nm 的 Ex 复场误差',fontsize=18,weight='bold')
fig.text(.064,.891,'左、中图共用色标，标注值为整面相对 L₂。右图按每个单胞中心指向设计焦点的角度分区。',fontsize=11,color='#42586C')
for j,(name,title) in enumerate([('T59','59° 独立测试'),('OA50','50° 历史回测')]):
    v=np.load(R/(name+'.npz'));r=json.loads((R/(name+'.json')).read_text());n=len(v['width'])
    high=float(v['angle'].max())
    for k,m in enumerate(['S64r','R33']):
        a=ax[j,k]
        im=a.imshow(v['error_'+m],origin='lower',cmap='magma',interpolation='nearest',vmin=0,vmax=40)
        a.contour(v['angle'],levels=[50,60],colors='white',linewidths=.68,alpha=.72)
        a.set_title(f"{title}     {m}   {r[m]['Ex']:.2f}%",fontsize=11.3)
        a.set_xticks([0,n//2,n-1]);a.set_yticks([0,n//2,n-1])
        if k==0:a.set_ylabel('y 单胞编号')
        if j==1:a.set_xlabel('x 单胞编号')
    groups=[(0,50),(50,60),(60,90)]
    a=ax[j,2]
    a.set_title('局部角度分组的 Ex 误差 (%)',fontsize=11.3)
    a.grid(axis='y',alpha=.22);a.set_axisbelow(True)
    for ix,m in enumerate(['S64r','R33']):
        arr=[]
        for lo,hi in groups:
            mask=((v['angle']>=lo)&(v['angle']<hi)).repeat(10,0).repeat(10,1)
            y=v['ref'][0][mask].astype('complex128')
            p=v[m][0][mask].astype('complex128')
            arr.append(100*np.sqrt((abs(y-p)**2).sum()/(abs(y)**2).sum()))
        bars=a.bar(np.arange(3)+(-.19 if ix==0 else .19),arr,width=.35,color=navy if ix==0 else green,label=m)
        a.bar_label(bars,fmt='%.1f',fontsize=9,padding=3)
    a.set_ylim(0,26);a.set_xticks(range(3),['<50°','50°–60°','≥60°'])
    a.legend(ncol=2,frameon=False,loc='upper left',borderaxespad=.1)
bar=fig.colorbar(im,cax=fig.add_axes([.084,.046,.483,.018]),orientation='horizontal',extend='max')
bar.outline.set_visible(False);bar.set_ticks([0,10,20,30,40])
fig.text(.62,.041,'单胞 Ex 误差 (%)   ·   白线标记 50° 和 60°',fontsize=10)
fig.savefig(R/'Ex532.png',dpi=143)
plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11.6,4.3))
fig.subplots_adjust(left=.072,right=.975,top=.77,bottom=.16,wspace=.24)
fig.text(.07,.903,'R33  /  模型选择与焦点附近的强度图误差',fontsize=16,weight='bold')
a=ax[0]
for mode,color,label in [('focus','#8994a2','强焦面约束'),('angle','#a069be','高角度加权'),('joint','#e29550','联合约束'),('plain',green,'普通微调')]:
    q=np.genfromtxt(D/f'models/{mode}/history.csv',delimiter=',',names=True)
    a.plot(q['step'],q['Ex'],label=label,color=color,linewidth=1.8)
a.scatter(280,12.4849,s=48,c=navy,zorder=4)
a.set(xlabel='训练步数',ylabel='Ex 误差 (%)',ylim=(11.5,22.5),xlim=(-10,1210))
a.set_title('56° 验证片的整面 Ex')
a.grid(alpha=.17);a.legend(ncol=2,frameon=False,loc='upper right',fontsize=9)
a=ax[1];a.grid(axis='y',alpha=.22);a.set_axisbelow(True)
for k,m in enumerate(['S64r','R33']):
    b=[json.loads((R/(s+'.json')).read_text())[m]['roi_I'] for s in ['T59','OA50']]
    bars=a.bar(np.arange(2)+(-.18 if k==0 else .18),b,width=.32,color=navy if k==0 else green,label=m)
    a.bar_label(bars,fmt='%.3f%%',fontsize=9,padding=3)
a.set_xticks([0,1],['59° 独立测试','50° 历史回测'])
a.set_title('目标附近 10 × 8 µm 区域的强度相对 L₂')
a.legend(frameon=False,ncol=2,loc='upper right')
a.set_ylim(0,2.95)
fig.savefig(R/'validation.png',dpi=143);plt.close(fig)
