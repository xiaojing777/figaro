import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import Polygon, Ellipse, FancyBboxPatch, Rectangle
from matplotlib.colors import to_rgb
mpl.rcParams.update({'font.family':'Arial','font.size':7,'pdf.fonttype':42,'axes.linewidth':.6,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.labelpad':3})
MIC,NEU,INK,GLOW='#E8702A','#3C8FD0','#333333','#7CC48A'
W,H=183,108
fig=plt.figure(figsize=(W/25.4,H/25.4))
bg=fig.add_axes([0,0,1,1]); bg.set(xlim=(0,W),ylim=(0,H)); bg.axis('off')
def axmm(x,y,w,h): return fig.add_axes([x/W,y/H,w/W,h/H])
def letter(s,x,y): bg.text(x,y,s,fontsize=8,fontweight='bold',va='baseline')
def arrow(x0,x1,y): bg.annotate('',(x1,y),(x0,y),arrowprops=dict(arrowstyle='-|>,head_width=.16,head_length=.32',lw=1,color=INK,shrinkA=0,shrinkB=0))

# ---------- a: method
IW=49.5; IH=IW*2/3; IY=63; mid=IY+IH/2; TY=IY+IH+2
letter('a',2,H-4)
def head(x,s,c='center'): bg.text(x,TY,s,ha=c,va='bottom',linespacing=1.15)
def smooth(pts,n=12):   # closed Catmull-Rom
    p=np.array(pts,float); out=[]
    for i in range(len(p)):
        a,b,c,d=p[i-1],p[i],p[(i+1)%len(p)],p[(i+2)%len(p)]
        for t in np.linspace(0,1,n,endpoint=False):
            out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3))
    return np.array(out)
# side view of a mouse brain, nose to the left; units ~mm on the page
bulb=smooth([(0,4.6),(1.2,6.6),(3.6,7.4),(5.6,7),(5.8,4.4),(3,3.4),(1,3.6)])
stem=smooth([(6,3.6),(10,1.6),(15,1.2),(19,1.8),(23,2.6),(26,2.6),(26,5),(22,6.5),(16,7),(9,6)])
cbl=smooth([(17.6,6),(17.4,10),(19.2,12.4),(22,12),(23.8,9.4),(23.6,6.4),(21.5,4.8),(19,4.8)])
crb=smooth([(4.4,5.4),(5,9),(7.6,12),(11.5,13.6),(15.5,13.2),(18.2,10.8),(18.8,7.6),(17,5),(13.5,3.8),(9,3.6),(6,4)])
nsl=9; sw=26/nsl; gap=.62; bx,by=2.5,mid-7.4; EDGE='#6B5148'
parts=[(stem,'#D9CFC8'),(bulb,'#E3CFC6'),(cbl,'#DDBFB2'),(crb,'#EFDCD3')]
fx=np.linspace(17,24.5,300)
folia=[np.c_[fx,y+.55*np.sin((fx-17)/7.5*np.pi)] for y in (6.1,7.6,9.1,10.5)]
folia=[f[Path(cbl).contains_points(f)] for f in folia]
yy=np.linspace(-1,16,3000)
def extent(x):   # vertical extent of the whole brain at x
    p=np.c_[np.full_like(yy,x),yy]; m=np.any([Path(g).contains_points(p) for g,_ in parts],axis=0)
    return yy[m].min(),yy[m].max()
for i in range(nsl):
    dx=bx+i*gap; lo,hi=i*sw,(i+1)*sw
    x0,x1=(lo-(1 if i==0 else 0),hi+(1 if i==nsl-1 else 0))
    clip=Rectangle((x0+dx,by-5),x1-x0,30,transform=bg.transData)
    for g,c in parts:
        bg.add_patch(Polygon(g+[dx,by],fc=c,ec=EDGE,lw=.55,zorder=2)).set_clip_path(clip)
        if g is cbl:
            for f in folia: bg.plot(f[:,0]+dx,f[:,1]+by,color=EDGE,lw=.45,zorder=2)[0].set_clip_path(clip)
    for x in ([lo] if i else [])+([hi] if i<nsl-1 else []):
        e=extent(x); bg.plot([x+dx]*2,[by+e[0],by+e[1]],color=EDGE,lw=.55,zorder=3)
head(18,'Mouse brain,\ncut into thin sections')
arrow(35.3,39.3,mid)
# microscope objective above a stained section on a slide
cx=50; sy=mid-9
bg.add_patch(Polygon([(cx-9.5,sy-2.6),(cx+7,sy-2.6),(cx+9.5,sy+2.6),(cx-7,sy+2.6)],fc='#EAF1F5',ec='#8797A1',lw=.6))
a=np.linspace(0,2*np.pi,200)
sx=5.2*np.cos(a); syy=1.9*np.sin(a)-.35*np.exp(-(sx/.8)**2)*np.sign(np.sin(a))
bg.add_patch(Polygon(np.c_[cx+sx,sy+syy],fc='#2F4F3A',ec='#2F4F3A',lw=.6))
rng=np.random.default_rng(3); n=0
while n<42:
    u,v=rng.uniform(-1,1,2)
    if u*u+v*v<.72 and not(abs(u)<.1 and abs(v)>.6):
        bg.plot(cx+5.2*u,sy+1.9*v,'o',ms=1.1,mew=0,color='#A5EBB3'); n+=1
top=sy+8.5
bg.add_patch(Polygon([(cx-.5,sy+.2),(cx+.5,sy+.2),(cx+1.9,top),(cx-1.9,top)],fc=GLOW,alpha=.55,lw=0))
def body(pts,fc): bg.add_patch(Polygon([(cx+x,top+y) for x,y in pts],fc=fc,ec='#4A5560',lw=.6,joinstyle='round'))
body([(-2,0),(2,0),(3.4,2.6),(-3.4,2.6)],'#C9D1D8')
body([(-3.4,2.6),(3.4,2.6),(3.4,8),(-3.4,8)],'#A9B4BD')
body([(-3.4,4.2),(3.4,4.2),(3.4,5),(-3.4,5)],GLOW)
body([(-4.3,8),(4.3,8),(4.3,10.6),(-4.3,10.6)],'#7F8C97')
head(cx,'Cells stained to glow,\nevery section photographed')
arrow(60.3,64.3,mid)
# real photograph and the cells found in it
z=np.load('../data/section.npz'); im=z['image'].astype(float); lab=z['found']; kind=z['kind']; um=float(z['micrometers_per_pixel'])
g=np.clip(im/.95,0,1)**.8
isM=np.r_[False,kind=='microglia'][lab]; isN=np.r_[False,kind=='neuron'][lab]
out=np.repeat((g*.45)[...,None],3,2)
for m,c in ((isM,MIC),(isN,NEU)): out[m]=np.array(to_rgb(c))*(.55+.45*g[m])[:,None]
out=np.clip(out*1.08,0,1)
P1,P2=66,131.5
for x,I in ((P1,np.repeat(g[...,None],3,2)),(P2,out)):
    ax=axmm(x,IY,IW,IH); ax.imshow(I,interpolation='lanczos',aspect='auto'); ax.axis('off')
    if x==P1: 
        L=100/um; x0=900-30-L
        ax.plot([x0,x0+L],[572,572],color='w',lw=1.5,solid_capstyle='butt')
        ax.text(x0+L/2,560,'100 µm',color='w',ha='center',va='bottom',fontsize=6.5,
                bbox=dict(fc='k',ec='none',alpha=.6,pad=.8))
head(P1+IW/2,'One photograph')
nM,nN=(kind=='microglia').sum(),(kind=='neuron').sum()
head(P2+IW/2,'Every cell found and classified')
for x,s,c in ((P2+3,f'{nN} neurons',NEU),(P2+IW/2+4,f'{nM} microglia',MIC)):
    bg.plot(x,IY-3,'o',ms=4,color=c,mew=0); bg.text(x+1.8,IY-3,s,va='center_baseline')
# network
nc=(P1+IW+P2)/2; xs=[nc-3.4,nc,nc+3.4]; L=[[-3,0,3],[-4.5,-1.5,1.5,4.5],[-1.5,1.5]]
for k in (0,1):
    for p in L[k]:
        for q in L[k+1]: bg.plot([xs[k],xs[k+1]],[mid+p,mid+q],color='#9AA3AA',lw=.5,zorder=1)
for k in range(3):
    for j,p in enumerate(L[k]):
        bg.plot(xs[k],mid+p,'o',ms=4.6,mfc=[NEU,MIC][1-j] if k==2 else 'w',mec=INK,mew=.6,zorder=3)
bg.text(nc,mid+7,'Network',ha='center',va='bottom')
arrow(P1+IW+1.5,P2-1.5,mid-8)

# ---------- b: agreement
PY,PH=10,34; LY=49.5
A=pd.read_csv('../data/agreement.csv'); r=np.corrcoef(A.expert,A.network)[0,1]
ax=axmm(13,PY,PH,PH); M=450
ax.plot([0,M],[0,M],color='#888',lw=.8,zorder=1)
ax.scatter(A.expert,A.network,s=9,fc='#444',ec='w',lw=.3,alpha=.85,zorder=2)
ax.set(xlim=(0,M),ylim=(0,M),xticks=range(0,401,100),yticks=range(0,401,100),xlabel='Cells counted by expert',ylabel='Cells counted by network')
ax.text(15,435,f'r = {r:.3f}\n{len(A)} photographs',va='top',fontsize=6.5)
ax.annotate('Equal counts',(120,120),(225,65),color='#666',fontsize=6.5,va='center',arrowprops=dict(arrowstyle='-',color='#888',lw=.5,shrinkA=1,shrinkB=3))
letter('b',2,LY); bg.text(13,LY,'Network agrees with expert')

# ---------- c,d: density by age
D=pd.read_csv('../data/density.csv'); R=['Cortex','Hippocampus','Thalamus','Cerebellum']
def dens(x,col,c,ymax,step,ttl,let):
    ax=axmm(x,PY,51,PH); rng=np.random.default_rng(1)
    for i,reg in enumerate(R):
        for s,age in ((-.2,'young'),(.2,'old')):
            v=D[(D.region==reg)&(D.age==age)][col].values
            ax.scatter(i+s+np.linspace(-.1,.1,len(v))[rng.permutation(len(v))],v,s=8,fc='w' if age=='young' else c,ec=c,lw=.7,zorder=2)
            ax.plot([i+s-.16,i+s+.16],[v.mean()]*2,color='k',lw=1.2,zorder=3)
            assert v.max()<=ymax
    ax.set(xlim=(-.5,3.5),ylim=(0,ymax),yticks=np.arange(0,ymax+1,step),xticks=range(4),ylabel=f'{col.capitalize()} per mm²')
    ax.set_xticklabels(R); ax.tick_params(axis='x',length=0)
    ax.yaxis.set_major_formatter(lambda v,_:f'{v:,.0f}')
    letter(let,x-12,LY); bg.text(x,LY,ttl)
    for dx,t,f in ((34.5,'Young','w'),(45.5,'Old',c)):
        bg.plot(x+dx,LY+.9,'o',ms=3,mfc=f,mec=c,mew=.7); bg.text(x+dx+1.5,LY,t,fontsize=6.5)
dens(62,'microglia',MIC,140,20,'More microglia in old mice','c')
dens(130,'neurons',NEU,3000,500,'Neurons unchanged','d')
fig.savefig('without.pdf'); fig.savefig('without.png',dpi=600)

from scipy.stats import ttest_ind
print('r',r,'mean diff',(A.network-A.expert).mean(),'SD',(A.network-A.expert).std())
for c in ('microglia','neurons'):
    for g_ in R:
        y,o=[D[(D.region==g_)&(D.age==k)][c] for k in('young','old')]
        print(c,g_,f'{y.mean():.1f} {o.mean():.1f} {100*(o.mean()/y.mean()-1):+.1f}% p={ttest_ind(y,o,equal_var=False).pvalue:.2g}')
areas=np.bincount(lab.ravel())[1:]; print('ids',len(np.unique(lab))-1,'area by kind',areas[kind=='microglia'].min(),areas[kind=='neuron'].max())
