"""Check alignment on long continuous trajectories for an oscillatory order law.
From growtest run python3 -B alignment_test.py. --write regenerates alignment.csv.
Dependencies are the same as targets.py with mpmath.
"""
import csv, os, subprocess, tempfile, sys, shutil
from pathlib import Path
import mpmath as mp
from alignment import designs
folder=Path(__file__).resolve().parent
cont="""      double r0=-log(bb)-.5*logtime, t=fmax(2.,r0), w=1/t, arg=t*t/4.;
      q+=w*(-.1+w*(.16+.04*w*sin(arg)));
      double dqb=(r0<=2.)?0.:w*w*(-.1+.32*w-.02*cos(arg)+.12*w*w*sin(arg))/bb;
"""
def observations(h):
    # Critical first two L1 means. Eliminate the first simplex block by
    # direct 3x3 solves so no simulated long values enter the predictor.
    D=mp.sqrt(h)*mp.gamma(mp.mpf("1.5"))
    b1=D*mp.mpf(".23")/(1+D)
    r=-mp.log(b1)
    qbar=mp.mpf(".5")+(-mp.mpf(".10")+mp.mpf(".16")/r)/r
    q=qbar+mp.mpf(".04")*mp.sin(r*r/4)/r**3
    X=mp.matrix(2,1)
    for n in (0,1):
        i=mp.mpf([".4",".1"][n])
        wi=mp.mpf(".2")
        inc=wi/(1+mp.mpf(".2")*wi)
        U=mp.lu_solve(mp.matrix([[1+D*inc,0,-D],[-D*inc,1+D,0],[0,-D,1+D]]),
                      mp.matrix([1-i,i,0]))
        X[n]=U[1]
    j1=mp.mpf(".4")*X[0]+mp.mpf(".7")*X[1]
    dk=lambda u:mp.gamma(2-u)*h**u
    wt=lambda u:2-2**(1-u)
    b2=(wt(q)*b1+dk(q)*j1)/(1+dk(q))
    L=-mp.log(h)
    def rho(change):
        H=(b2+change-wt(qbar)*b1)/dk(qbar)+(b2+change)-mp.mpf(".23")
        return -r*H/(L*mp.mpf(".23"))
    return b1,rho

def run(curve):
    z=1
    mp.mp.dps=65
    a,p,c,c1,bv,K,j0=map(mp.mpf,(".5",".25","-.10",".16",".75","1.875",".23"))
    C0=mp.mpf(".3")/mp.sqrt(mp.pi)
    m=mp.exp(-c/a)
    A=(mp.sqrt(1+4*K*C0*m*m)-1)/(2*K)
    pref=C0*m*m/(p*(2*K*A+1))
    theta0,_,*exact=designs(z,65)
    rows=[]
    for k,th in zip((36,72,144),exact):
        h=mp.mpf(2)**(-k);L=-mp.log(h);R=a*L
        b1,rho=observations(h)
        for name,theta in [('limit',theta0),('aligned',th)]:
            T=theta/(h*h)
            def implicit(y):
                t=p*mp.log(T)-mp.log(bv*y)
                u=c/t+c1/t**2
                return K*y*y+y-C0*mp.gamma(1-a)*T**(-u)/mp.gamma(1-a-u)
            ref=mp.findroot(implicit,A)
            gap=p*mp.log(T)-mp.log(bv*ref)+mp.log(b1)
            if name=='aligned':assert abs(gap)<mp.mpf("1e-55")
            med=ref-pref*rho(0)
            radius=mp.mpf(".01")*mp.sqrt(h)/L**3
            pred=[ref-pref*rho(s*radius) for s in (-1,1)]
            raw=[]
            for panels in (20,28,36):
                Q=curve('A',float(T**(-p)),float(T),m=panels,d=7,depth=118)
                val=float(T**p)*Q.end[0]
                raw.append(float(val))
            spread=max(raw)-min(raw)
            err=L**2*abs(raw[-1]-med)
            noisy=L**2*max(abs(raw[-1]-x) for x in pred)
            assert noisy>=err
            row=dict(k=k,design=name,theta=float(theta),gap=float(gap),
                     b1=float(b1),rho_hat=float(rho(0)),A_bar=float(ref),prediction=float(med),
                     Z20=raw[0],Z28=raw[1],Z36=raw[2],spread=spread,
                     L2dev=float(err),L2noisy=float(noisy))
            rows.append(row)
            print(k,name,row['gap'],row['L2dev'],row['L2noisy'],spread,flush=True)
    return rows
if __name__=='__main__':
    if not __debug__: raise SystemExit("Keep Python assertions enabled.")
    with tempfile.TemporaryDirectory() as scratch:
        shutil.copytree(folder.parent/'replication/Caputo_L1_audit',Path(scratch)/'Caputo_L1_audit')
        work=Path(scratch)/'Caputo_L1_audit'
        f=work/'collocation.cpp'
        s=f.read_text();f.write_text(s[:s.index('      double t=(single?')]+cont+s[s.index('      dq[4]'):])
        subprocess.run(['g++','-std=c++17','-fPIC','-fno-math-errno','-march=native','-O3','-shared','-DDEG=7','collocation.cpp','-o','colloc7.so'],cwd=work,check=True)
        sys.path.insert(0,str(work))
        from reference import Curve
        rows=run(Curve)
    csvpath=folder/'alignment.csv'
    if '--write' in sys.argv:
        with csvpath.open('w') as out:
            w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    else:
        with csvpath.open() as data:
            records=list(csv.DictReader(data))
        assert len(records)==len(rows)
        for r,d in zip(rows,records):
            for key,value in r.items():
                if key in ('k','design'):assert str(value)==d[key]
                else:assert abs(float(d[key])-value)<(1e-8 if key.startswith('L2') else 5e-12)
        print('Matched',len(rows),'alignment designs.')
