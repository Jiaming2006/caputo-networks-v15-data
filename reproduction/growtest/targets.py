"""Independent targets for the 119 fits. Build the supplied Radau solver in a temporary tree."""
from pathlib import Path
import os,sys,shutil,subprocess,tempfile,math,csv
root=Path(__file__).resolve().parent
cont="""      double r0=-log(bb)-.5*logtime, r=fmax(2.,r0), u=1/r;
      q+=u*(-.1+u*(.16+.04*u*sin(r)));
      double dqb=(r0<=2.)?0.:u*u*(-.1+.32*u-.04*u*cos(r)+.12*u*u*sin(r))/bb;
"""
disc="""
 if(b==0)return .5;
 double r=fmax(2.,-log(b));
 return .5+(-.1+(.16+.04*sin(r)/r)/r)/r;
"""
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def check(work):
    sys.path.insert(0,str(work))
    sys.path.insert(0,str(root.parent/'benchmark'))
    from reference import Curve
    from disc.short import run
    import numpy as np
    from methods import profile,update
    from math import sqrt,pi,log,exp
    checks=read(root/'checks.csv');est=read(root/'results.csv');refs=[];preds=[]
    P=profile(.5,76)
    for row in checks:
        j=int(row['j']); k=2*j; m=2**j; x=1/m; L=k*log(2)
        n=m*m if j<=10 else m
        U=[]
        for panels,d,spacing in ((8,6,.25),(12,7,.19),(16,7,.15)):
            Q=Curve('A',x,2.**(2*k),m=panels,d=d,depth=118)
            Z=m*Q.end[0]
            bd=Q.p[:,0]+Q.p[:,-1]
            peak_b=(bd[:,4]*.75+bd[:,5]*.25).max()
            Y,_=run('A',k,1.,1.,n,spacing=spacing)
            mean=Y[:,4:].mean(axis=1)*x
            gap=max(abs(mean[i-1]-float(row[t])) for t,i in [('bk',int(row['k'])),('bM',m),('b2',2)])
            V=Curve('A',x,n,-L,m=panels,d=d,depth=118).dense(1,n)
            e=Y-V;values=np.abs(np.c_[e,-e[:,:2]-e[:,2:4]]).max(axis=1)/.4
            E=values.max();peak=int(1+values.argmax());U.append((Z,E))
            refs.append(dict(j=j,n=n,panels=panels,d=d,spacing=spacing,Z=Z,E=E,peak=peak,margin=values[0]-values[1:].max(),peak_b=peak_b,mean_check=gap))
            print('reference',j,n,panels,Z,E,peak,peak_b,gap,flush=True)
            assert gap<1e-11
        print('spread',j,*np.ptp(U,axis=0),flush=True)
        trials=[(r['method'],int(r['sign_k']),int(r['sign_M']),int(r['sign_2']),float(r['s_hat'])) for r in est if int(r['j'])==j]
        for sign in (-1,0,1):
            y=update(.5,L,float(row['b1']),float(row['b2'])+sign*float(row['epsk']),float(row['j1']))
            trials.append(('second_update',0,0,sign,-log(y)))
        for name,k1,M1,sign,s in trials:
            args=(L,1.,1.875,.3/sqrt(pi),.75,.23,exp(-s))
            Zp,Ep,I=P.predict(*args,'direct')
            Zf,Ef,J=P.predict(*args,'fft')
            assert abs(Zp-Zf)+abs(Ep-Ef)<5e-13 and I==J
            preds.append(dict(j=j,method=name,sign_k=k1,sign_M=M1,sign_2=sign,s_hat=s,Z_pred=Zp,E_pred=Ep,index=I,Z_error=abs(Zp-Z),E_error=abs(Ep-E)))
    for name,rows in (('targets',refs),('transfer',preds)):
        f=root/(name+'.csv')
        if '--write' in sys.argv:
            with f.open('w') as h:
                w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        else:
            ref=read(f);assert len(ref)==len(rows)
            for r,s in zip(rows,ref):
                assert r.keys()==s.keys()
                for key,v in r.items():
                    if isinstance(v,str): assert s[key]==v
                    elif isinstance(v,int): assert int(s[key])==v
                    else: assert math.isclose(float(s[key]),v,abs_tol=5e-9,rel_tol=1e-10),(key,s[key],v)
        print('Wrote' if '--write' in sys.argv else 'Matched',name,len(rows))
with tempfile.TemporaryDirectory() as name:
    shutil.copytree(root.parent/'replication/Caputo_L1_audit',Path(name)/'Caputo_L1_audit')
    work=Path(name)/'Caputo_L1_audit'
    f=work/'collocation.cpp'
    s=f.read_text();f.write_text(s[:s.index('      double t=(single?')]+cont+s[s.index('      dq[4]'):])
    f=work/'disc/solve.cpp';s=f.read_text();a=s.index(' if(law==3)')
    f.write_text(s[:a]+disc+s[s.index('\n}',a):])
    subprocess.run(['bash','build.sh'],cwd=work,check=True)
    check(work)
