"""Additional fully matched L1 runs. New simulations, not interpolated estimates.
Complete the four-law diagonal family and scan 9 window points at 3 time ratios.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from experiment import *
from itertools import product
sys.path.insert(0,str(root/'disc'))
from long import residual
from pathlib import Path
def cases():
    for a,k,z in product('CD',range(4,9),(-1,0,1)):
        yield 'match',a,k,z,1,0
    for a,c,i in product('ABCD',(.25,1,4),range(-4,5)):
        if c==1 and abs(i) in (0,4):continue
        yield 'scan',a,6,i/4,c,0
def both(case):
    rec,nodes,blocks=one(case)
    _,law,k,z,c,_=case
    n=int(c*2**(3*k)); a=rec['alpha']
    h=rec['h']; fac=rec['T']**(a/2)
    x,f=l1(law,k,z,c,n,.28)
    y,g=l1(law,k,z,c,n,.22,save=2**k)
    checks=[residual(x[:i],k,law,z,c) for i in (2**k,n//2,n)]
    z1=fac*(.5*f[6]+f[7]);z2=fac*(.5*g[6]+g[7])
    md=f[1]/f[0]-2+2**(1-a)
    rad,mz,ez,jz=inverse(a,z,z1)
    assert abs(md-rec['M'])<1e-11 and max(checks)<1e-10 and abs(z1-z2)<1e-9 and np.max(abs(x[:2**k]-y))<1e-10
    assert 0<f[2]<f[3]<1 and f[4]>=0 and f[5]<=1.4
    details=dict(tag=rec['tag'],law=law,k=k,z=z,c=c,Nlong=n,Z_discrete=z1,Z_finer=z2,
        Z_gap=abs(z1-z2),Z_continuous=rec['Z'],continuous_gap=abs(z1-rec['Z']),Zhat=rec['Zhat'],Zhat_rel_discrete=error(rec['Zhat'],z1),
        b1=f[0],b2=f[1],M=md,Enorm=rec['Enorm'],Ehat=rec['Ehat'],Ehat_rel=rec['Ehat_rel'],nstar=rec['nstar'],
        radicand=rad,inverse_valid=int(rad>0),MZ=mz,EfromZ_disc=ez,EfromZ_disc_rel=error(ez,rec['Enorm']),jZ=jz,
        direction=np.max(abs(f[6:]*fac/z1-v)),qmin=f[2],qmax=f[3],min_state=f[4],max_B=f[5],
        direct_Tf=checks[0],direct_half=checks[1],direct_T=checks[2],max_direct_residual=max(checks))
    for j,name in enumerate(names[:6]):details[name]=f[6+j]
    ck=[[rec['tag'],i,*x[i-1]] for i in [*range(1,2**k+1),*(2**j for j in range(k+1,int(math.log2(n))+1))]]
    return rec,nodes,blocks,details,ck
if __name__=='__main__':
    recs=[];nodes=[];blocks=[];out=[];ck=[]
    with ProcessPoolExecutor(max_workers=min(3,int(os.getenv("NPROC","2")))) as pool:
        for item,u,b,r,c in pool.map(both,list(cases())):
            recs.append(item);nodes.extend(u);blocks.extend(b);out.append(r);ck.extend(c)
            print(item['tag'],r['Z_discrete'],r['max_direct_residual'],r['radicand'],flush=True)
    write_dic('matched_short',recs);write_dic('matched_long',out)
    for suffix,values in [('nodes',nodes),('blocks',blocks)]:
        with (data/(suffix+'.csv')).open() as f:cols=next(csv.reader(f))
        write_rows('matched_'+suffix,cols,values)
    write_rows('matched_checkpoints',['tag','n',*('U_'+n for n in names[:6])],ck)
