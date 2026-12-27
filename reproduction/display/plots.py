"""Generate article and supplementary figures and tabular fragments in the source tree."""
from pathlib import Path
import csv,os,math
from statistics import median
import matplotlib as mpl
mpl.use('pgf')
from matplotlib.ticker import NullLocator
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
(here.parent/'figures').mkdir(exist_ok=True)
def read(fn):
    with (here.parent/fn).open(newline='') as f:return list(csv.DictReader(f))
data=read("benchmark/summary.csv")
raw=read("benchmark/results.csv")
def query(g,l,s,m):
    r,=[t for t in data if (t['group'],t['laws'],t['subset'],t['method'])==(g,l,s,m)]
    q=[t for t in raw if t['group']==g and t['law'] in l and t['method']==m and (s=='all' or 'k'+t['k']==s)]
    assert len(q)==int(r['n'])
    for col in ('Zpct','Epct','Zcorrpct','Ecorrpct'):
        if r[col] and l in ('AB','ABC') and all(t[col] for t in q):
            assert abs(float(r[col])-median(float(t[col]) for t in q))<1e-10
    return r
def printrows(name,rows):
    (here/(name+'.tex')).write_text('\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)+'\n')
vals=[]
methods=['ratio','one','inv','zero','deb']
for g,t in [('primary','Primary'),('dense','Dense'),('matched','Single trajectory'),('joint','16 nodes')]:
    refs=[query(g,'ABC','all',m) for m in methods]
    r=refs[0]
    vals.append([t,r['n']]+[f"{float(v[col]):.2f}" for col in ('Zpct','Epct') for v in refs])
printrows('grids',vals)
vals=[]
for m,label in zip(methods,[r'Ratio $M_h$',r'Update $M_h^{(1)}$',r'Root $M_h^{\rm inv}$',r'Substitute $M_h^{(0)}$',r'Bias removal $M_h^{\rm db}$']):
    r=query('primary','AB','all',m)
    vals.append([label]+[f"{float(r[col]):.3f}" for col in ('Zpct','Epct','Zcorrpct','Ecorrpct','ZcorrpctMax','EcorrpctMax')])
printrows('corrected',vals)
os.environ.update(SOURCE_DATE_EPOCH='1798059600',FORCE_SOURCE_DATE='1')
mpl.rcParams.update({'pgf.texsystem':'pdflatex','pgf.rcfonts':False,'font.family':'serif',
 'text.usetex':True,'pgf.preamble':r'\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,amssymb}\pdfinfoomitdate=1\pdftrailerid{}',
 'font.size':9.5,'axes.labelsize':9.5,'xtick.labelsize':8.7,'ytick.labelsize':8.7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.pad':2.6,'ytick.major.pad':2.6,'legend.frameon':False,'legend.fontsize':9.2,
 'lines.linewidth':1.27,'lines.markersize':4.3,'lines.markeredgewidth':.96})
blue='#0B589B';rust='#B8440D';teal='#007665';gray='#59636C'
def panel(a,k,title):
    a.set_axisbelow(True)
    a.grid(axis='y',color='#dce1e4',lw=.5)
    a.set_title(r'\textbf{'+k+r'}\enspace '+title,loc='left',fontsize=10.1,pad=7)
def setup():
    f,ax=plt.subplots(1,2,figsize=(158/25.4,2.79))
    f.subplots_adjust(left=.101,right=.988,bottom=.30,top=.857,wspace=.365)
    return f,ax
f,ax=setup()
for i,a in enumerate(ax):
    panel(a,'ab'[i],['Near-critical amplitude','Maximum nodal error'][i])
    x=list(range(6,26,2))
    for m,name,col,ls,mk in [('ratio','Ratio',gray,':','^'),('inv','Full inversion',blue,'--','s'),('one','One update',rust,'-','o')]:
        y=[float(query('primary','AB','k'+str(k),m)['ZE'[i]+'corrpct']) for k in x]
        a.plot(x,y,color=col,ls=ls,marker=mk,mfc='white',label=name)
    a.set_yscale('log'); a.yaxis.set_minor_locator(NullLocator())
    ticks=[[.05,.1,.2,.5,1,2,5,10],[.2,.5,1,2,5,10,20]][i]
    a.set_yticks(ticks,labels=[r'$%g$'%v for v in ticks]);a.set_ylim([(.04,11),(.16,30)][i])
    a.set_xticks([6,10,14,18,22,24]);a.set_xlabel(r'Refinement index $k$')
    a.set_ylabel(r'Median deviation (\%)')
f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,0),ncol=3,columnspacing=2.3)
f.savefig(here.parent/'figures'/'paired.pdf');plt.close(f)
R=[r for r in read('sharp_tests/data/converse.csv') if int(r['panels'])==16]
ks=[int(r['k']) for r in R]; assert ks==[12,16,20,24,48,96,192,384,504]
f,ax=setup()
for i,a in enumerate(ax):
    panel(a,'ab'[i],['Amplitude separation','Error separation'][i])
    y=[-float(r['R2_delta_'+'ZE'[i]]) for r in R]
    lim=-float(R[0]['pred_limit_'+'ZE'[i]])
    a.axhline(lim,c=gray,lw=1.05,ls=(0,(4,2.3)))
    a.set_xscale('log',base=2)
    col=[blue,teal][i]
    a.plot(ks,y,color=col)
    a.plot(ks[:3],y[:3],ls='',mfc=col,mec=col,marker='o',ms=4.8)
    a.plot(ks[3:],y[3:],ls='',mfc='white',mec=col,marker='o',ms=4.8)
    a.set_xticks([12,24,48,96,192,384],labels=['12','24','48','96','192','384'])
    a.set_xlim(10.6,570)
    a.set_ylim([(.067,.267),(.42,2.55)][i])
    ticks=[[.08,.12,.16,.20,.24],[.5,1,1.5,2,2.5]][i]
    a.set_yticks(ticks,labels=[r'$%g$'%v for v in ticks])
    a.set_xlabel(r'Refinement index $k$')
    a.set_ylabel([r'$-r_h^2\,\Delta Z$',r'$-r_h^2\,\Delta\mathcal{E}$'][i])
    a.text(13,lim+[.007,.075][i],r'$%.5f$'%lim,c=gray,fontsize=9)
h=[Line2D([],[],ls='',color=gray,marker='o',label='Full error scan'),Line2D([],[],ls='',marker='o',mfc='white',mec=gray,label='76-step scan'),Line2D([],[],ls='--',c=gray,label='Analytic limit')]
f.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,0),ncol=3,columnspacing=1.9)
f.savefig(here.parent/'figures'/'separation.pdf');plt.close(f)
R=read('benchmark/noise_summary.csv')
X=read('precision/known.csv')
rows=[]
for k in (6,24):
    for s,label in [('0.5',r'$0.01x$'),('0.75',r'$0.01x^{3/2}$'),('log2',r'$0.01x/L^2$')]:
        vals=[]
        for mode in ('known','estimated','replaced'):
            for m in methods[:3]:
                if mode=='replaced':x=max(float(t['dm']) for t in X if int(t['k'])==k and t['scale']==s and t['method']==m)
                else:
                    t,=[t for t in R if t['order']==mode and int(t['k'])==k and t['scale']==s and t['method']==m]
                    x=float(t['dmMax'])
                vals.append(f'{x*1000:.{max(0,2-math.floor(math.log10(x*1000)))}f}')
        rows.append([k,label,*vals])
printrows('noise',rows)
# The limiting query locations are derived from the coefficient recurrence.
R=[r for r in read('prefix/prefix.csv') if int(r['panels'])==16]
M=math.exp(-.04); G=math.gamma(1.5); C=.3/math.sqrt(math.pi)
A=2*C*M*M/(1+math.sqrt(1+4*1.875*C*M*M)); ell=-math.log(.75*A)
coef=[G]
for j in range(2,77):
    coef.append(G*M+sum((2*math.sqrt(i)-math.sqrt(i-1)-math.sqrt(i+1))*coef[j-i-1] for i in range(1,j)))
xi=[-math.log(.23*c) for c in coef]
assert max(xi)<1.60 and 2.3<ell<2.4
f,ax=setup()
a=ax[0];panel(a,'a','Locations sampled by the scheme')
xx=[-1.2+i/200 for i in range(901)]
yy=[max(0.,1-((u-2.35)/.65)**2)**8 for u in xx]
a.fill_between(xx,yy,color='#FAE4D7')
a.plot(xx,yy,color=rust)
a.plot(xi,[0]*len(xi),ls='',marker='|',ms=8,mec=blue,mew=.88)
a.plot([ell,ell],[0,1.02],ls='--',lw=.9,c=teal)
a.text(-1.04,.18,r'$a_1,\ldots,a_{76}$',color=blue)
a.annotate(r'$b_*$',(ell,.77),xytext=(.83,.78),color=teal,arrowprops=dict(arrowstyle='->',lw=.8,color=teal))
a.set_xlim(-1.18,3.26);a.set_ylim(-.105,1.14)
a.set_yticks([0,.25,.5,.75,1],labels=['0','0.25','0.5','0.75','1'])
a.set_xticks([-1,0,1,2,3]);a.set_ylabel(r'Perturbation $H(u)/0.02$');a.set_xlabel(r'Logarithmic shift $u$')
a=ax[1];panel(a,'b','Separation with identical records')
ks=[int(r['k']) for r in R]
for i,col in enumerate((blue,rust)):
    key='ZE'[i];y=[-1e3*float(r['gap'+key]) for r in R]
    lim=-1e3*float(R[0]['limit'+key])
    a.axhline(lim,c=col,ls=(0,(4,2)),lw=.9)
    a.plot(ks,y,color=col,marker='os'[i],mfc='white')
    a.text(17 if i==0 else 46,lim+.25,r'$%.3f$'%lim,color=col,fontsize=8.7)
a.set_xscale('log',base=2);a.set_xticks(ks,labels=[str(k) for k in ks]);a.set_xlim(14.2,306)
a.set_ylim(0.,9.85);a.set_yticks([0,2,4,6,8])
a.set_ylabel(r'$10^3 R^2$ times absolute gap');a.set_xlabel(r'Refinement index $k$')
h=[Line2D([],[],c=blue,marker='o',mfc='white',label='Amplitude'),Line2D([],[],c=rust,marker='s',mfc='white',label='Nodal error maximum'),Line2D([],[],ls='--',c=gray,label='Analytic limits')]
f.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,0),ncol=3,columnspacing=1.9)
f.savefig(here.parent/'figures'/'prefix.pdf');plt.close(f)

# Same observation noise, four ways to estimate the argument of both profiles.
transfers=read('growtest/transfer.csv')
levels=list(range(6,19,2))
def cornermax(j,method,column):
    rows=[r for r in transfers if int(r['j'])==j and r['method']==method and
          any(int(r[s]) for s in ('sign_k','sign_2','sign_M'))]
    assert len(rows)==(4 if method=='extrapolate' else 2)
    return max(float(r[column]) for r in rows)
f,ax=setup()
for i,a in enumerate(ax):
    panel(a,'ab'[i],['Continuous amplitude','Largest observed error'][i])
    for method,name,col,ls,mk in [
        ('last_only','Last mean',gray,':','^'),('second_invert','Inversion',blue,'--','s'),
        ('second_update','One update',rust,'-.','D'),('extrapolate','Two fits',teal,'-','o')]:
        y=[1000*cornermax(j,method,'ZE'[i]+'_error') for j in levels]
        a.plot(levels,y,color=col,ls=ls,marker=mk,mfc='white',label=name)
    a.set_yscale('log');a.yaxis.set_minor_locator(NullLocator())
    ticks=[[.2,.5,1,2,5,10],[.5,1,2,5,10,20]][i]
    a.set_yticks(ticks,labels=[r'$%g$'%v for v in ticks])
    a.set_ylim([(.18,11),(.46,35)][i])
    a.set_xticks(levels);a.set_xlabel(r'Record length exponent $j$')
    a.set_ylabel(r'$10^3$ times absolute deviation')
    if i==1: a.axvline(11,color='#98A6B0',lw=.7,ls=(0,(2,3)),zorder=0)
f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,0),ncol=4,columnspacing=1.4)
f.savefig(here.parent/'figures'/'growing.pdf');plt.close(f)

truth={int(t['j']):float(t['s']) for t in read('growtest/results.csv')}
levels=[]
for j in range(6,19,2):
    row=[j]
    for method in ['second_ratio','second_update','second_invert','last_only','extrapolate','known_c1']:
        cases=[r for r in transfers if int(r['j'])==j and r['method']==method and
               any(int(r[x]) for x in ('sign_2','sign_M','sign_k'))]
        assert len(cases)==(4 if method=='extrapolate' else 2)
        err=(2*j*math.log(2))**2*max(abs(float(r['s_hat'])-truth[j]) for r in cases)
        row.append(f'{err:.4f}')
    levels.append(row)
printrows('lengths',levels)

# Three implementations, matched observations within each panel.
levels=list(range(6,19,2))
full=read('growtest/summary.csv')
once=read('growtest/single_predictions.csv')
late=read('growtest/explicit_summary.csv')
f,ax=setup()
for idx,a in enumerate(ax):
    key=('extrapolate','known_c1')[idx]
    direct=('explicit_extrapolate','explicit_known')[idx]
    panel(a,'ab'[idx],[r'Unknown $c_1$, rows $k,M$',r'Known $c_1$, row $M$'][idx])
    for src,method,name,col,ls,mk in [
        (full,key,'Full fit',blue,'-','o'),(once,key,'One trial per mean',rust,'--','s'),
        (late,direct,'Direct estimate',teal,'-.','D')]:
        y=[]
        for level in levels:
            rows=[r for r in src if int(r['j'])==level and r['method']==method and
                  (src is not once or int(r['sign_M']) or int(r['sign_k']))]
            assert len(rows)==((4,2)[idx] if src is once else 1)
            y.append(max(float(r['L2_error']) for r in rows))
        a.plot(levels,y,color=col,ls=ls,marker=mk,mfc='white',label=name)
    a.set_yscale('log');a.yaxis.set_minor_locator(NullLocator())
    ticks=([.1,.2,.5,1,2],[.2,.5,1,2,5,10])[idx]
    a.set_yticks(ticks,labels=[r'$%g$'%v for v in ticks])
    a.set_ylim([(.069,2.57),(.12,18.5)][idx])
    a.set_xticks(levels);a.set_xlabel(r'Record length exponent $j$')
    a.set_ylabel(r'$L^2|\widehat s-s|$')
f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,0),ncol=3,columnspacing=1.55)
f.savefig(here.parent/'figures'/'effort.pdf');plt.close(f)
pair=read('growtest/alignment.csv')
out=[]
for k in (36,72,144):
    x,y=[[r for r in pair if r['design']==u and int(r['k'])==k][0] for u in ('limit','aligned')]
    out.append([k]+[f'{float(r[col]):.6f}' for col in ('theta','L2dev','L2noisy') for r in (x,y)])
printrows('alignment',out)
