"""Recreate the audit figure from computed CSVs. Optional, requires Matplotlib only."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent/'data'
def load(n):
    with (D/(n+'.csv')).open() as f:return list(csv.DictReader(f))
rows=load('fixed_summary')
ink='#17354A'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#C2D2DD','xtick.major.size':0,'ytick.major.size':0,'ytick.minor.size':0})
fig,ax=plt.subplots(2,2,figsize=(13,9))
fig.subplots_adjust(left=.08,right=.965,top=.815,bottom=.11,wspace=.24,hspace=.52)
fig.text(.08,.949,'Predicting the critical amplitude and the maximum L1 error',weight='bold',size=19)
fig.text(.08,.91,'Panels a–c show the largest relative deviation over z = −1, 0, 1.   Fixed error horizon  $T_f=1$,   $h=2^{-k}$,   $T=h^{-2}$.',size=12)
colors=['#11627F','#C14E22','#784C9F','#19816A']
leg=[]
for i,(col,tit) in enumerate([('max_Zhat_pct','a   Two-step feedback to amplitude'),('max_Ehat_pct','b   Two-step feedback to maximum error'),('max_EfromZ_pct','c   Amplitude to maximum error')]):
    p=ax.flat[i]
    for j,key in enumerate('ABCD'):
        a=[(int(x['k']),float(x[col])) for x in rows if x['law']==key]
        h,=p.semilogy(*zip(*a),lw=2,c=colors[j],marker=['o','s','^','D'][j],ms=5,markeredgecolor='white',markeredgewidth=.6)
        if i==0:leg.append(h)
    p.set_title(tit,loc='left',pad=12,fontsize=13,fontweight='bold')
    p.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:g}%'))
    p.set_xticks(range(6,26,2));p.set_xlabel('Refinement index k',labelpad=5)
    p.grid(axis='y',color='#DEEAED');p.set_axisbelow(True);p.tick_params(pad=6)
fig.legend(leg,['A   Log correction','B   Cancellation','C   Slow oscillation','D   Smooth order'],frameon=False,ncol=4,loc='center left',bbox_to_anchor=(.07,.868),fontsize=11)
p=ax[1,1];rr=[r for r in load('paired') if r['group']=='peak' and float(r['z'])==0]
x=[int(r['k']) for r in rr];y=[1e6*(float(r['E3'])-float(r['E2'])) for r in rr]
p.bar(x,y,color=[colors[0] if h<0 else colors[1] for h in y],width=1.25)
p.set_xticks(x);p.axhline(0,color=ink,lw=1)
p.grid(axis='y',color='#DEEAED');p.set_axisbelow(True);p.tick_params(pad=6)
p.set_xlabel('Refinement index k',labelpad=5)
p.set_title('d   Peak shift in B at $z=0$,  $T_f=2^{-52}$',loc='left',pad=12,fontsize=13,fontweight='bold')
p.text(58,200,'Step 3 larger',c=colors[1],weight='bold');p.text(71.8,-225,'Step 2 larger',ha='right',c=colors[0],weight='bold')
p.annotate('+2.04',xy=(64,2.04),xytext=(64,90),ha='center',arrowprops=dict(arrowstyle='-',color=ink))
fig.text(.08,.027,'In d, bars show the normalized error at step 3 minus that at step 2, multiplied by $10^6$.   This shortened horizon is a separate experiment.',fontsize=10)
fig.savefig(D/'evidence.png',dpi=155)
