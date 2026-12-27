"""Rebuild the comparative tables and the two new vector graphics from observations."""
from pathlib import Path
import csv,os
import matplotlib as mpl
mpl.use('pgf')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
here=Path(__file__).resolve().parent
(here.parent/'figures').mkdir(exist_ok=True)
def read(name):return list(csv.DictReader((here/(name+'.csv')).open()))
def val(v):
    x=float(v)
    return f'{x:.4f}' if x<.2 else f'{x:.2f}'
def printrows(name,lines):
    (here/(name+'.tex')).write_text('\n'.join(' & '.join(map(str,r))+r' \\' for r in lines)+'\n')
rows=read('summary')
def stats(r,methods):
    return [val(r[m+t]) for t in 'ZE' for m in methods]
C=[]
for g,l in [('Primary',r) for r in ('A','B','C','ABC','D')]+[('Dense','ABC')]:
    r=next(r for r in rows if r['grid']==g and r['laws']==l)
    C.append([g,'A--C' if l=='ABC' else l,r['n']]+stats(r,('unit','ratio','inv','law')))
printrows('primary',C)
levels=read('levels')
printrows('coarse',[[r['k'],r['n']]+stats(r,('unit','ratio','inv')) for r in levels if r['grid']=='Matched'])
os.environ.update(SOURCE_DATE_EPOCH='1798059600',FORCE_SOURCE_DATE='1')
mpl.rcParams.update({'pgf.texsystem':'pdflatex','pgf.rcfonts':False,'font.family':'serif',
 'text.usetex':True,'pgf.preamble':r'\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,amssymb}\pdfinfoomitdate=1\pdftrailerid{}',
 'font.size':9.4,'axes.labelsize':9.4,'xtick.labelsize':8.7,'ytick.labelsize':8.7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.pad':2.6,'ytick.major.pad':2.6,'legend.frameon':False,'legend.fontsize':9.0,
 'lines.linewidth':1.25,'lines.markersize':4.2,'lines.markeredgewidth':.95})
blue='#0B589B';rust='#B8440D';teal='#007665';gray='#5D6770'
def figure(name,record,series,xticks,yticks,titles):
    f,ax=plt.subplots(1,2,figsize=(155/25.4,2.92))
    f.subplots_adjust(left=.105,right=.988,bottom=.29,top=.868,wspace=.39)
    for i,(a,k,t,title) in enumerate(zip(ax,'ab','ZE',titles)):
        a.set_axisbelow(True)
        a.grid(axis='y',color='#dce1e4',lw=.51)
        a.set_title(r'\textbf{'+k+r'}\enspace '+title,loc='left',fontsize=10.1,pad=8)
        for label,m,l,color,ls,mark in series:
            S=[r for r in record if not l or r['law']==l]
            x=[int(r['k']) for r in S]
            y=[float(r[m+t+('pct' if l else '')]) for r in S]
            a.plot(x,y,color=color,ls=ls,marker=mark,mfc='white',label=label)
        a.set_yscale('log')
        a.set_xticks(xticks)
        a.set_yticks(yticks[i],labels=[r'$%g$'%v for v in yticks[i]])
        a.yaxis.set_minor_locator(NullLocator())
        a.set_ylabel(('Relative' if name=='fine' else 'Median')+r' deviation (\%)')
        a.set_xlabel(r'Refinement index $k$')
        if name=='fine':
            a.set_xscale('log',base=2)
            a.set_xticks(xticks,labels=[str(v) for v in xticks])
            a.set_xlim(21,212)
            a.set_ylim((.0007,1.8) if not i else (.0014,4.1))
        else:
            a.set_ylim((.70,24) if not i else (.065,70))
    f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,0),ncol=len(series),columnspacing=1.9,handlelength=2.)
    f.savefig(here.parent/'figures'/(name+'.pdf'))
    plt.close(f)
figure('bias',[r for r in levels if r['grid']=='Primary'],[(r'Unit factor','unit','',gray,':','^'),(r'Ratio $M_h$','ratio','',blue,'--','s'),(r'Inversion $M_h^{\rm inv}$','inv','',rust,'-','o')],[6,10,14,18,22,24],[[1,2,5,10,20],[.1,.3,1,3,10,30]],['Near-critical amplitude','Maximum error'])
figure('fine',read('prefix'),[(l+' '+t,k,l,c,s,m) for l,c in [('A',blue),('B',rust)] for t,k,s,m in [('inversion','inv','--','s'),('corrected','cor','-','o')]], [24,48,96,192],[[.001,.01,.1,1],[.003,.01,.03,.1,.3,1,3]], ['Critical amplitude','First 76 steps'])
