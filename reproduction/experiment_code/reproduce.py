"""Regenerate typeset numerical rows, vector figures, and consistency statistics."""
from pathlib import Path
import csv, math
from functools import lru_cache
import numpy as np
import matplotlib as mpl
mpl.use('pgf')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, NullLocator
here=Path(__file__).resolve().parent
figs=here.parent/'figures'
figs.mkdir(exist_ok=True)
def read(name):
    def num(x):
        try:return float(x)
        except ValueError:return x
    with (here/(name+'.csv')).open() as f:
        return [{k:num(v) for k,v in r.items()} for r in csv.DictReader(f)]
def save(name,rows):
    with (here/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader(); w.writerows(rows)
def close(x,y):
    assert abs(x-y)<5e-9,(x,y)
@lru_cache(None)
def coefficients(a):
    # Expansion p_j(m) = G (A_j + m (A_1 + ... + A_{j-1})).
    G=math.gamma(2-a)
    P=G*math.gamma(1+a)
    k1=2-2**(1-a)
    D=2**a-P
    H=1/(1+a)-.5+a*(2-a)/12
    chi=(D-k1)/(1+D)
    J=math.ceil(max(2,2**(2+a)*a*H/chi,(4*a/chi)**(1/(2-2*a))))
    assert J in (76,3171)
    k=-np.diff(np.arange(J+1,dtype=float)**(1-a),2)
    A=np.ones(J)
    for j in range(1,J):
        A[j]=k[:j] @ A[j-1::-1]
    B=np.arange(1,J+1,dtype=float)**a/P-np.r_[0.,np.cumsum(A)[:-1]]
    assert min(A)>0 and min(B)>0
    return G*A,G*B
def F(a,m):
    x,y=coefficients(a)
    e=abs(x-m*y)
    return e.max(),e.argmax()+1
K=1.875
def amp(a,z,m):
    c0=.3/math.gamma(1-a)
    return (np.sqrt(z*z+4*K*c0*m*m)-z)/(2*K)
def pct(pred,obs):return 100*abs(pred-obs)/abs(obs)
def direct_feedback(x):
    # Exact L1 weights at the first two nodes, independent of history quadrature.
    a,h,t,l=x['alpha'],x['h'],x['T'],x['law']
    lam=1-x['z']*t**(-a/2)
    rate=lam*.2/1.04
    d=math.gamma(2-a)*h**a
    # Eliminate S^1,R^1 from the two local three-by-three systems.
    den=1+d+d*rate*(1+d/(1+d))
    j1=(.4*(.4+d*rate)+.7*(.1+d*rate))/den
    b1=d*.23/(1+d)
    r=math.log(2/b1)
    q={'A':.5-.09/r,'B':.5-.5*math.log(math.pi/4)/r,
       'C':.5+(-.065+.05*math.sin(2*math.log(r)))/r,
       'D':.7+.4*b1/(1+2*b1)}[l]
    d2=math.gamma(2-q)*h**q
    b2=((2-2**(1-q))*b1+d2*j1)/(1+d2)
    return b1,b2,b2/b1-(2-2**(1-a))
def compute(row,disc=False):
    x=row.copy()
    m,z,a,E=x['M'],x['z'],x['alpha'],x['Enorm']
    Z=x['Z_fine'] if disc else x['Z']
    assert x['T']==x['c']*2**(2*x['k']) and m>0
    b1,b2,md=direct_feedback(x)
    x.update(b1_direct=b1,b2_direct=b2,M_direct=md,diff_direct=abs(md-m))
    assert x['diff_direct']<5e-12
    if not disc:
        close(x['b1']/b1,1.)
        close(x['b2']/b2,1.)
        close(m,x['b2']/x['b1']-(2-2**(1-a)))
        close(E,max(x['E1'],x['E2'],x['E3'],x['E4']))
    pred,j=F(a,m)
    rad=(K*Z**2+z*Z)/(.3/math.gamma(1-a))
    x.update(Z=Z,Zhat=amp(a,z,m),Zplain=amp(a,z,1.),Ehat=pred,jhat=j,
        Zpct=pct(amp(a,z,m),Z),plainpct=pct(amp(a,z,1.),Z),
        Epct=pct(pred,E),rad=rad,MZ='',EfromZ='',jZ='',invpct='')
    if rad>0:
        x['MZ']=math.sqrt(rad)
        x['EfromZ'],x['jZ']=F(a,x['MZ'])
        x['invpct']=pct(x['EfromZ'],E)
    return x
ident={x['tag']:x for x in read('identifiers')}
matched=[compute(dict(**ident[y['tag']],**{k:v for k,v in y.items() if k!='tag'}),True)
         for y in read('matched_check')]
cont=[compute(x) for x in read('continuous')]
scans={y['tag']:y for y in read('short_check')}
assert len(scans)==len(cont)==194 and len(matched)==156
for x in cont:
    y=scans[x['tag']]
    for name in ('M','Z','Enorm'):close(x[name],y[name])
    assert x['nstar']==y['peak']
main=[x for x in cont if x['group'] in ('main','extended')]
assert len(main)==108 and all(x['Tf']==x['c']==1 for x in main)
assert sum(x['Nlong'] for x in matched)==276480000
assert sum(x['N'] for x in cont)==276871040
print('Maximum two-step discrepancy',max(x['diff_direct'] for x in matched+cont))
print('Matched, max residual in the 3 x 156 direct checks',
        max(max(r[n] for n in ('at_one','at_half','at_T')) for r in matched))
print('Nonpositive radicands',[r['tag'] for r in matched if r['rad']<=0])
print('Matched runs, largest relative inverse error',max((r['invpct'],r['tag']) for r in matched if r['rad']>0))
print('Mismatch in main runs',sum(r['jhat']!=r['nstar'] for r in main))
print('Max direction defect at k=24', max(r['direction'] for r in main if r['k']==24))
print('Max amplitude % for different time factors at k=16')
for c in (.25,1,4):
    q=[x for x in cont if x['k']==16 and x['c']==c and x['law'] in 'ABC']
    assert len(q)==27
    print(c,max(x['Zpct'] for x in q))
print('B, c=1, z=-1, k=24')
print(next(x for x in main if x['law']=='B' and x['z']==-1 and x['k']==24))
for y in read('direct'):
    x=next(r for r in matched if r['tag']==y['tag'])
    close(x['Z'],y['Z_direct'])
    close(x['Enorm'],y['Enorm'])
    close(x['rad'],y['radicand'])
    if x['rad']>0:close(x['EfromZ'],y['EfromZ_disc'])
    print('stress',x['tag'],x['Z'],x['rad'],x['MZ'],x['Enorm'],x['EfromZ'],x['invpct'],
         abs(x['Z']-y['Z_direct']),abs(x['Enorm']-y['Enorm']))
cross=read('crosscheck')
assert len(cross)==24*6
for name in ('Z_abs_delta','E_abs_delta'):
    print(name,max(x[name] for x in cross if x[name]!=''))
peakdata=sorted((x for x in cont if x['group']=='peak'),key=lambda x:x['k'])
for y in read('peak_check'):
    x=next(r for r in peakdata if r['k']==y['k'])
    close(x['E3'],y['E3_Radau'])
    close(x['E2'],y['E2_Radau'])
    if x['k']==64:print('Peak separation',x['E3']-x['E2'],'control', y['max_diff_err'])
for i,x in enumerate(read('positive')):
    close(x['scaled_by_nu_f0'],x['max_error']*8/x['h']**.5)
    if i:close(math.log2(prev/x['max_error']),x['observed_order'])
    prev=x['max_error']
    assert x['peak']==1
print('Positive feedback, finest',x)
# The maximum-deviation tables use four significant digits.
def fmt(x):
    return f'{x:.{max(0,3-math.floor(math.log10(x)))}f}'
refrows=[];disrows=[]
for l in 'ABCD':
    el=[x for x in main if x['law']==l]
    def get(k):return next(x for x in el if x['k']==k and x['z']==0)
    for k in (16,24):
        group=[x for x in el if x['k']==k]
        assert len(group)==3
        order=get(k)['alpha']+.5*math.log2(get(22)['Enorm']/get(24)['Enorm'])
        refrows.append(' & '.join([l,str(k)]+[fmt(max(r[f] for r in group)) for f in
             ('plainpct','Zpct','Epct','invpct')]+[str(int(get(k)['nstar']))])+r' \\')
        if k==24:print('Critical order',l,order)
    g=[x for x in matched if x['law']==l and x['k']==8]
    assert len(g)==3
    center=next(x for x in g if x['z']==0)
    disrows.append(' & '.join([l]+[f'{center[f]:.5f}' for f in ('M','Z','Enorm')]
                +[fmt(max(x[f] for x in g)) for f in ('Zpct','Epct','invpct')])+r' \\')
# At the same critical parameter compare observations, two-step
# predictions and genuine asymptotic limits. Use the measured maximum
# over the full short grid for the column labelled observed.
pairrows=[]
for letter,limit in [('A',math.exp(.18)),('B',math.pi/4)]:
    r=next(x for x in main if x['law']==letter and x['k']==24 and x['z']==0)
    assert r['Tf']==r['c']==1 and r['alpha']==.5
    f_limit,n_limit=F(.5,limit)
    assert n_limit=={'A':1,'B':3}[letter]
    vals=[r['M'], r['Z'],r['Zhat'],amp(.5,0,limit),r['Enorm'],r['Ehat'],f_limit]
    pairrows.append(' & '.join([letter]+[f"{x:.5f}" for x in vals])+r' \\')
# Fixed observations, two leading predictions. Each row is a parameter
# combination. The dense window intersects the primary grid in nine cases.
def paired_deviations(r):
    Z0 = pct(amp(r['alpha'],r['z'],1.),r['Z'])
    E0 = pct(F(r['alpha'],1.)[0],r['Enorm'])
    return [Z0,r['Zpct'],E0,r['Epct']]
dense=[x for x in cont if x['k']==16 and x['law'] in 'ABC']
assert len(dense)==81 and len({r['tag'] for r in dense} & {r['tag'] for r in main})==9
comparisons=[]
for name,group in [('Primary',main),('Dense',dense)]:
    for r in group:
        vals=paired_deviations(r)
        comparisons.append(dict(grid=name,tag=r['tag'],law=r['law'],k=int(r['k']),
                z=r['z'],c=r['c'],amp_unit_pct=vals[0],amp_two_pct=vals[1],
                err_unit_pct=vals[2],err_two_pct=vals[3],
                both_lower=int(vals[1]<vals[0] and vals[3]<vals[2])))
save("comparison",comparisons)
comparisonrows=[]
for grid,law in [('Primary',a) for a in ('A','B','C','ABC','D')]+[('Dense','ABC')]:
    subset=[r for r in comparisons if r['grid']==grid and r['law'] in law]
    medians=[np.median([r[v] for r in subset]) for v in
             ('amp_unit_pct','amp_two_pct','err_unit_pct','err_two_pct')]
    label='A--C' if law=='ABC' else law
    entries=[grid,label,str(len(subset))]+[f'{v:.2f}' if v>=1 else f'{v:.4f}' for v in medians]
    comparisonrows.append(' & '.join(entries)+r' \\')
for name,rows in [('continuous',refrows),('matched',disrows),('pair',pairrows),('comparison',comparisonrows)]:
    tex='\\newcommand{\\Num'+name.title()+'Rows}{%\n'+'\n'.join(rows)+'%\n}\n'
    (here/(name+'_rows.tex')).write_text(tex)
for name,rows in [('matched',matched),('continuous',cont)]:
    keys='tag law k z c b1_direct b2_direct M_direct diff_direct M Z Enorm Zhat Ehat jhat rad MZ EfromZ jZ plainpct Zpct Epct invpct'.split()
    save(name+'_metrics',[{f:r[f] for f in keys} for r in rows])
# Vector figures. Coordinates and typographic measurements are in inches or points.
import os
os.environ.update(SOURCE_DATE_EPOCH='1798059600',FORCE_SOURCE_DATE='1')
from matplotlib.ticker import FuncFormatter
mpl.rcParams.update({'pgf.texsystem':'pdflatex','pgf.rcfonts':False,'font.family':'serif',
 'text.usetex':True,'pgf.preamble':r'\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,amssymb}\pdfinfoomitdate=1\pdftrailerid{}',
 'font.size':9.5,'axes.labelsize':9.6,'xtick.labelsize':8.8,'ytick.labelsize':8.8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.pad':2.6,'ytick.major.pad':2.6,'legend.frameon':False,'legend.fontsize':8.7,
 'legend.borderaxespad':0,'legend.borderpad':0,'legend.handlelength':1.75,
 'legend.handletextpad':.46,'legend.columnspacing':1.05,'legend.labelspacing':.26,
 'lines.linewidth':1.24,'lines.markersize':4.7,'lines.markeredgewidth':1.0})
blue='#0B589B';rust='#B8440D';dark='#233646';teal='#007665';gray='#5D6770'
def init(titles):
    f,ax=plt.subplots(1,2,figsize=(155/25.4,2.83))
    f.subplots_adjust(left=.095,right=.985,bottom=.30,top=.875,wspace=.33)
    for b,k,t in zip(ax,'ab',titles):
        b.set_axisbelow(True)
        b.grid(axis='y',color='#dce1e4',lw=.51)
        b.set_title(r'\textbf{'+k+r'}\enspace '+t,loc='left',fontsize=10.1,pad=8)
    return f,ax
def legend(ax,columns,handles=None):
    ax.legend(handles=handles,loc='center',bbox_to_anchor=(.49,-.405),ncols=columns)
def out(f,name):
    for ax in f.axes:
        for axis in (ax.xaxis,ax.yaxis):
            if isinstance(axis.get_major_formatter(),ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(lambda x,pos:r'$%g$'%x))
    f.savefig(figs/(name+'.pdf'))
    plt.close(f)
def v(rows,name):return np.asarray([r[name] for r in rows])
f,(a,b)=init(('Minima at half order','Equal errors, distinct amplitudes'))
xx,yy=coefficients(.5)
for n,clr,ls,mk,name in [(76,blue,'-','o','All steps'),(2,rust,'--','s','First two')]:
    # Exact intersection of the decreasing branch with the upper envelope.
    m0=min((xx[0]+xx[1:n])/(yy[0]+yy[1:n]))
    ms=np.sort(np.r_[np.linspace(.72,.80,2501),m0])
    a.plot(ms,abs(xx[:n,None]-yy[:n,None]*ms).max(axis=0),color=clr,ls=ls,label=name)
    a.plot(m0,abs(xx[:n]-m0*yy[:n]).max(),ls='none',marker=mk,mfc='white',ms=5,color=clr,zorder=4)
a.set(xlim=(.719,.801),xticks=[.72,.74,.76,.78,.80],ylim=(.018,.078),
      yticks=[.02,.03,.04,.05,.06,.07],ylabel='Error coefficient',xlabel=r'Factor $m$')
legend(a,2)
s=np.linspace(-1.6,1.6,500)
for m,clr,ls,label in [(math.pi/5,blue,'-',r'$m=\pi/5$'),(3*math.pi/10,rust,'--',r'$m=3\pi/10$')]:
    close(F(.5,m)[0],math.gamma(1.5)/5)
    b.plot(s,(np.hypot(s,2*m)-s)/2,ls=ls,color=clr,label=label)
b.set(xlim=(-1.6,1.6),ylim=(.1,2.2),xticks=[-1.5,-.75,0,.75,1.5],yticks=[.5,1,1.5,2],
      xlabel=r'$gz/\sqrt{K C_0}$',ylabel=r'$\sqrt{K/C_0}\,\mathcal{A}(z,m)$')
legend(b,2)
out(f,'inverse')
f,(a,b)=init(('Laws A and B across the threshold','Law C at criticality'))
for l,color,mk,style in [('A',blue,'o','-'),('B',rust,'s','--')]:
    rows=sorted([r for r in cont if r['k']==16 and r['law']==l and r['c']==1],key=lambda r:r['z'])
    assert len(rows)==9
    a.plot(v(rows,'z'),v(rows,'Z'),ls='none',color=color,marker=mk,markerfacecolor='white',zorder=3)
    a.plot(v(rows,'z'),v(rows,'Zhat'),ls=style,color=color)
zz=np.linspace(-1,1,250)
a.plot(zz,amp(.5,zz,1.),ls=':',lw=1.35,color=gray)
a.set(xlim=(-1.06,1.06),ylim=(.06,.74),xticks=[-1,-.5,0,.5,1],
      yticks=[.1,.3,.5,.7],ylabel=r'Amplitude $Z$',xlabel=r'Window parameter $z$')
legend(a,3,[Line2D([],[],marker=m,markerfacecolor='white',color=c,ls=s,label=l)
          for m,c,s,l in [('o',blue,'-','A'),('s',rust,'--','B'),('None',gray,':',r'$m=1$')]])
rows=sorted((r for r in cont if r['law']=='C' and r['z']==0 and r['c']==1 and (r['k']>=48 or r['k']%6==0)),key=lambda r:r['k'])
assert [r['k'] for r in rows]==[6,12,18,24,48,56,96,104,192,200]
kk=np.geomspace(6,200,501);rr=.5*kk*np.log(2);L=rr+np.log(2)
vals=np.exp(-2*rr*(-.065+.05*np.sin(2*np.log(L)))/L)
b.plot(kk,vals,color=dark,label=r'$m_h$')
b.plot(v(rows,'k'),v(rows,'M'),color=teal,marker='o',linestyle='none',mfc='none',mew=.88,ms=4.65,label=r'$M_h$')
b.plot(v(rows,'k'),v(rows,'MZ'),color=rust,marker='x',linestyle='none',ms=3.25,mew=.86,label=r'$M_Z$')

b.set(xlim=(0,206),xticks=[0,40,80,120,160,200],ylim=(.91,1.31),
      yticks=[.95,1.05,1.15,1.25],ylabel='Correction factor',xlabel=r'Refinement index $k$')
b.xaxis.set_major_formatter(ScalarFormatter());b.xaxis.set_minor_locator(NullLocator())
legend(b,3)
out(f,'window')
f,(a,b)=init(('Error at $z=-1$','Location of the maximum at $z=0$'))
rows=sorted((r for r in main if r['law']=='B' and r['z']==-1),key=lambda r:r['k'])
for key,color,mk,ls,label in [('Enorm',dark,'o','-',r'$\mathcal{E}_h$'),
  ('Ehat',blue,'s','--',r'$\mathcal{F}_\alpha(M_h)$'),('EfromZ',rust,'^','-.',r'$\mathcal{F}_\alpha(M_Z)$')]:
    a.plot(v(rows,'k'),v(rows,key),color=color,marker=mk,ls=ls,mfc='white',label=label)
a.set(xlim=(5.4,24.6),xticks=[6,10,14,18,22,24],ylim=(.024,.42),
      ylabel='Normalized error',xlabel=r'Refinement index $k$')
a.set_yscale('log')
a.set_yticks([.03,.05,.08,.12,.2,.35],labels=['0.03','0.05','0.08','0.12','0.20','0.35'])
a.yaxis.set_minor_locator(NullLocator())
legend(a,3)
kk=v(peakdata,'k')
dd=1e4*(v(peakdata,'E3')-v(peakdata,'E2'))
b.axhline(0.,color=dark,lw=.75)
b.plot(kk,dd,color=gray,lw=1.,zorder=2)
for mask,clr,mk,label in [(dd<0,blue,'s','Step 2'),(dd>0,rust,'o','Step 3')]:
    b.plot(kk[mask],dd[mask],ls='none',marker=mk,ms=5,mfc=clr,mec=clr,zorder=3,label=label)
b.set(xlim=(57.3,72.7),xticks=kk,ylim=(-3.9,4.15),yticks=[-3,-2,-1,0,1,2,3,4],
      ylabel=r'$10^4(\varepsilon_3-\varepsilon_2)$',xlabel=r'Refinement index $k$')
legend(b,2)
out(f,'cancellation')
gr=read('../graphs/graph_results')
ks=[8,10,12,14,16]
def worst(l,key):
    z=[]
    for k in ks:
        sel=[r[key] for r in gr if r['k']==k and r['law']==l]
        assert len(sel)==12
        z.append(max(sel))
    return z
f,(a,b)=init(('Network direction','Amplitude under law A'))
for l,clr,mk,ls in [('A',blue,'o','-'),('R',rust,'s','--')]:
    a.plot(ks,worst(l,'direction'),color=clr,marker=mk,ls=ls,mfc='white',label='Law '+l)
a.set_yscale('log')
a.set_yticks([.003,.01,.03,.1,.3],labels=['0.003','0.01','0.03','0.10','0.30'])
a.yaxis.set_minor_locator(NullLocator())
a.set(xlim=(7.6,16.4),xticks=ks,ylim=(.0026,.33),ylabel='Direction defect',xlabel=r'$\log_2 T$')
legend(a,2)
for key,clr,mk,ls,label in [('unit_pct',dark,'+',':',r'$1$'),('limit_pct',rust,'s','--',r'$e^{0.18}$'),('proxy_pct',blue,'o','-',r'$M_h$')]:
    b.plot(ks,worst('A',key),color=clr,marker=mk,ls=ls,mfc='none',ms=(6 if key=='unit_pct' else 4.6),label=label)
b.set(xlim=(7.6,16.4),xticks=ks,ylim=(9.4,36),yticks=[10,15,20,25,30,35],
      ylabel=r'Relative deviation (\%)',xlabel=r'$\log_2 T$')
legend(b,3)
out(f,'graphs')

# Deterministic perturbations of the first two computed feedback means.
from itertools import product
def fit_order(b,h):
    def calibration(a):
        d=math.gamma(2-a)*h**a
        return .23*d/(1+d)
    left,right=.2,.9
    assert calibration(right)<b<calibration(left)
    for _ in range(64):
        a=(left+right)/2
        if calibration(a)>b:left=a
        else:right=a
    return (left+right)/2
perturbed=[]; noise_rows=[]
for k in (8,12,16,20,24):
    r=next(row for row in main if row['law']=='A' and row['z']==0 and row['k']==k)
    h=r['h']
    line=[str(k),f"{r['mh']:.5f}",f"{r['M']:.5f}"]
    for power in (.75,.5):
        eps=.01*h**power
        samples=[]
        for i,j in product((-1,1),repeat=2):
            b1=r['b1']+i*eps
            b2=r['b2']+j*eps
            a=fit_order(b1,h)
            m=b2/b1-2+2**(1-a)
            samples.append(dict(tag=r['tag'],k=k,power=power,sign1=i,sign2=j,eps=eps,
                 b1obs=b1,b2obs=b2,alpha_est=a,M_est=m,alpha_err=abs(a-.5),M_err=abs(m-r['M'])))
        perturbed.extend(samples)
        for key in ('alpha_err','M_err'):
            line.append(fmt(max(t[key] for t in samples)))
    noise_rows.append(' & '.join(line)+r' \\')
save('perturbations',perturbed)
(here/'noise_rows.tex').write_text('\\newcommand{\\NumNoiseRows}{%\n'+'\n'.join(noise_rows)+'%\n}\n')
print('Limiting corner discrepancy',.01*(3-math.sqrt(2)+math.exp(.18))/(.23*math.gamma(1.5)-.01))
