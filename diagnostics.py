"""Figure 2. Read measured rows. No fitted asymptotic curve."""
import csv,os,math
from pathlib import Path
import matplotlib as mpl
mpl.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
here=Path(__file__).resolve().parent
def data(name):
    with (here/name).open(newline='') as f: return list(csv.DictReader(f))
os.environ.update(SOURCE_DATE_EPOCH="1798059600",FORCE_SOURCE_DATE="1")
mpl.rcParams.update({"pgf.texsystem":"pdflatex","pgf.rcfonts":False,"font.family":"serif",
 "text.usetex":True,"pgf.preamble":r"\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,amssymb}\pdfinfoomitdate=1\pdftrailerid{}",
 "font.size":9.5,"axes.labelsize":9.5,"xtick.labelsize":8.7,"ytick.labelsize":8.7,
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
 "xtick.major.size":3,"ytick.major.size":3,"xtick.major.width":.6,"ytick.major.width":.6,
 "xtick.major.pad":2.6,"ytick.major.pad":2.6,"legend.frameon":False,"legend.fontsize":8.8,
 "lines.linewidth":1.27,"lines.markersize":4.3,"lines.markeredgewidth":.96})
blue="#0B589B";rust="#B8440D";teal="#007665";gray="#59636C"
f,(a,b)=plt.subplots(1,2,figsize=(6.2,2.09))
f.subplots_adjust(left=.104,right=.992,bottom=.234,top=.855,wspace=.38)
a.set_title(r"\textbf{a}\enspace Error at fixed time",loc="left",fontsize=10)
b.set_title(r"\textbf{b}\enspace Selection without a radius",loc="left",fontsize=10)
r=data('endpoint/laplace.csv')
x=np.array([float(v["f_N"]) for v in r]);y=np.array([float(v["scaled_d1_6"]) for v in r])
a.plot(x,y,"o-",markerfacecolor="white",color=blue,label=r"Computed")
a.plot(x,y[4]+.5*np.log(2)*(x-x[4])-.033,ls="--",color=rust,label=r"Slope $(\log 2)/2$")
a.set_ylim(.30,.594);a.set_xlabel(r"$\log[\log(1/h)/\log(1/t_*)]$");a.set_ylabel(r"$v_N/\beta$");a.set_xticks([.3,.4,.5,.6,.7,.8]);a.set_yticks([.3,.4,.5,.6])
a.legend(loc="lower right",borderaxespad=.12,handlelength=1.65,handletextpad=.4)
r=data('blind/summary.csv')
base=np.zeros(4)
for k,color in zip(range(2,7),[blue,"#509FB2",teal,"#E4A647",rust]):
    count=np.array([sum(int(v["k"+str(k)]) for v in r if float(v["A"])==A) for A in [1,8,32,64]])
    b.bar(range(4),count,bottom=base,color=color,width=.62,edgecolor="white",linewidth=.35,label="$%d$"%k)
    base+=count
assert np.all(base==352)
b.set_xticks(range(4),["1","8","32","64"]);b.set_xlim(-.55,4.7);b.set_ylim(0,360)
b.set_yticks([0,88,176,264,352]);b.set_ylabel("Sign patterns");b.set_xlabel(r"Noise multiplier $A$")
b.legend(loc="center right",title=r"$\widehat{k}$",borderaxespad=.04,handlelength=.88,handletextpad=.36,labelspacing=.24)
(here/"reproduction/figures").mkdir(exist_ok=True)
f.savefig(here/"reproduction/figures/diagnostics.pdf")
