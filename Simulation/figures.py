"""Rebuild the two vector figures used in the text."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from model import BASE,OUT
import os
from pathlib import Path
from matplotlib import font_manager as fm
for font in Path(os.environ.get('TNR_DIR',BASE/'fonts')).glob('*'):
    if font.suffix.lower() in ('.ttf','.otf'): fm.fontManager.addfont(str(font))
family='Times New Roman'
for weight,style in [('normal','normal'),('bold','normal'),('normal','italic')]:
    fm.findfont(fm.FontProperties(family=family,weight=weight,style=style),fallback_to_default=False)
mpl.rcParams.update({'font.size':9.5,'font.family':family,'mathtext.fontset':'custom',
 'mathtext.rm':family,'mathtext.it':family+':italic','mathtext.bf':family+':bold',
 'mathtext.sf':family,'mathtext.tt':family,'mathtext.cal':family,'mathtext.fallback':None,'axes.spines.top':False,
 'axes.spines.right':False,'axes.labelcolor':'#163044','axes.edgecolor':'#96a8b5',
 'xtick.color':'#364e62','ytick.color':'#364e62','pdf.fonttype':42,'axes.linewidth':.7,
 'legend.frameon':False,'legend.fontsize':8.4,'axes.titleweight':'bold','axes.titlesize':10})
ink='#163044';blue='#1664aa';teal='#00887d';gold='#c15a26'
def save(fig,name):
    fig.savefig(BASE/'paper'/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight',pad_inches=.035,dpi=210)
    plt.close(fig)
def render(old,data,periodic,allbounds,rows,results):
    fig,(ax,bx)=plt.subplots(2,1,figsize=(3.44,3.1),gridspec_kw={'hspace':.48})
    for d,col,lab in [(periodic,gold,'Periodic'),(data,blue,'Triggered')]:
        ax.semilogy(d['time'],d['error'],color=col,lw=1.18,label=lab)
    ax.set(xlim=(0,20),ylabel='Error norm',yticks=[1e-5,1e-3,1e-1,10])
    ax.legend(loc='upper right');ax.grid(True,alpha=.18);ax.set_title('(a)  Optimization error',loc='left',color=ink)
    times,ids=data['triggers'].T
    bx.scatter(times,ids+1,s=21,marker='|',color=teal,linewidths=1.05)
    bx.set(yticks=np.arange(1,7),ylim=(.5,6.5),xlim=(0,20),ylabel='Node',xlabel='Time (s)')
    bx.grid(True,alpha=.18);bx.set_title('(b)  Local triggers after initialization',loc='left',color=ink)
    save(fig,'trajectory')
    fig,(ax,bx)=plt.subplots(2,1,figsize=(3.44,3.1),gridspec_kw={'hspace':.64})
    for pos,row in zip([2,1,0],results['examples']):
        ax.plot([row['b_min'],row['b_max']],[pos]*2,color=blue,lw=3,solid_capstyle='round')
        ax.scatter([row['b_true']],[pos],color=gold,zorder=4,s=19)
    ax.set(yticks=[0,1,2],yticklabels=[r'$b_4$  |  1, 5',r'$b_4$  |  1',r'$b_2$  |  1'],
            xlim=(-10,10),ylim=(-.6,2.6),xticks=[-10,-5,0,5,10])
    ax.grid(axis='x',alpha=.2);ax.set_title('(a)  Compatible centers by observer set',loc='left',color=ink)
    us=[r['U'] for r in rows]
    vals=np.array([results['one_observer_by_U'][str(u)] for u in us])
    bx.fill_between(us,vals[:,0],vals[:,2],color=teal,alpha=.14,label='Range')
    bx.plot(us,vals[:,1],'-o',c=teal,ms=3,lw=1.2,label='Median')
    bx.set(xticks=[0,8,16,24,32],ylim=(-.35,10.6),ylabel='Radius',xlabel='Edge bound  $U$')
    bx.grid(True,alpha=.18);bx.legend(loc='lower right',ncol=2,columnspacing=1,handlelength=1.2)
    bx.set_title('(b)  Privacy of local minimizers',loc='left',color=ink)
    save(fig,'intervals')

if __name__=='__main__':
    import json,csv
    from scipy.io import loadmat
    from model import simulate
    r=json.loads((OUT/'summary.json').read_text())
    with (OUT/'capacities.csv').open() as stream: rows=[{'U':float(x['U'])} for x in csv.DictReader(stream)]
    render(None,loadmat(OUT/'revised.mat',squeeze_me=True),simulate(periodic=True)[0],None,rows,r)
