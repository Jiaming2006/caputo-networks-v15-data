"""Direct, uncompressed L1 convolution at every step for three inverse stress cases."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from experiment import *
sys.path.insert(0,str(root/'disc'))
from check import all_history
from crosscheck import rebuild
x,c,_=rebuild(5)
results=[];prefix=[]
for k,ratio in ((4,1),(5,1),(6,.25)):
    h=2.**-k; z=-1; T=ratio/h**2; N=int(T/h);n=2**k
    u=all_history('B',k,z,ratio,N)
    fast,info=l1('B',k,z,ratio,N,.28)
    loss=-sqrt(h)*ratio**(-.25)
    y=Curve('B',loss,n,-k*log(2),m=16,d=7,depth=130).dense(1,n)
    Z=T**.25*(.3+sqrt(h)*(.5*u[-1,2]+u[-1,3]))
    Zr=T**.25*Curve('B',loss,T,m=16,d=7,depth=130).end[0]
    err=abs(u[:n][:,[2,3,4,5,6,7,0,1]]-all8(y)).max(axis=1)/.4
    ref=next(r for r in csv.DictReader(open(data/'same_step.csv')) if r['law']=='B' and float(r['z'])==z and float(r['c'])==ratio and int(r['k'])==k)
    tag=ref['tag']; Z0=float(ref['Z_disc'])
    rad=(1.875*Z*Z-Z)*sqrt(pi)/.3
    E=max(err);MZ=sqrt(rad) if rad>0 else None
    pred=float(max(abs(x-MZ*c))) if MZ else None
    relative=abs(pred-E)/E if MZ else None
    gap=abs(fast-u[:,2:]).max()
    cons=abs(u[:,:2]+u[:,2:4]+u[:,4:6]).max()
    assert max(gap,cons,abs(Z0-Z),abs(E-float(ref['Enorm'])),abs(Zr-float(ref['Z_cont'])))<1e-8
    assert int(err.argmax()+1)==int(ref['nstar'])
    assert (MZ is not None)==bool(int(ref['inverse_valid']))
    if MZ:assert abs(relative-float(ref['EfromZ_disc_rel']))<1e-8
    results.append(dict(tag=tag,Nlong=N,short_N=n,Z_direct=Z,Z_disc_delta=abs(Z-Z0),Z_refined=Zr,Z_cont_delta=abs(Zr-float(ref['Z_cont'])),
        U_diff_max=gap,scaled_mass_defect=cons,Enorm=E,nstar=err.argmax()+1,E_delta=abs(E-float(ref['Enorm'])),
        radicand=rad,MZ=MZ,EfromZ_disc=pred,relative_deviation=relative))
    for i in range(n):prefix.append([tag,i+1,*u[i],*y[i],err[i]])
    print(results[-1],flush=True)
write_dic('stress',results)
write_rows('stress_nodes',['tag','n',*('direct_'+t for t in ['S1','S2']+names[:6]),*('refined_'+t for t in names[:6]),'Enorm'],prefix)
