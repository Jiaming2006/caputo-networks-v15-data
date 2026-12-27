"""Independent long-step L1 runs for the same models as the unit-interval tests."""
from shared import (np,os,write,read,here,d,W,u,w,cases,inputs,init,Bstar,
                    direction,direct,residual)
import subprocess, ctypes as ct, tempfile
from concurrent.futures import ThreadPoolExecutor

def sample(case):
    law,k,z=case
    h,T,lam=inputs(k,z)
    y=np.empty((T+1,4,d))
    finer=np.empty_like(y)
    qinfo=np.empty(6)
    ainfo=np.empty(6)
    for path,dx,info in [(y,.22,qinfo),(finer,.18,ainfo)]:
        path[0]=init
        ret=march(d,T,1.,dx,'ABC'.index(law),lam,W,u,path,info)
        assert ret==0 and info[0]>=0 and info[1]<Bstar and info[2]<2e-11
    delta=max(np.abs(y[j:j+4096]-finer[j:j+4096]).max() for j in range(0,T+1,4096))
    Z=T**.25*(w@y[-1,1])
    Z2=T**.25*(w@finer[-1,1])
    defect=abs(y[-1,1:]*T**.25/Z-direction).max()
    cosine=[]
    for a,b in zip(y[-1,1:],direction):
        cosine.append(float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b))))
    del finer
    length=min(T,1024)
    prefix=direct(law,1.,length,lam)
    diff=abs(prefix-y[:length+1]).max()
    res=[residual(y,n,law,1.,lam) for n in (T//2,T)]
    assert diff<1e-11 and max(res)<1e-11 and delta<1e-10 and abs(Z2-Z)<1e-10
    if law=='A' and k<=8:
        old=next(r for r in archived if r['law']=='A' and int(r['k'])==2*k and int(r['z'])==z)
        assert abs(float(old['Z'])-Z)<1e-11 and abs(float(old['direction'])-defect)<1e-11
    return dict(law=law,k=k,z=z,T=T,tau=1,lam=lam,Z=Z,Z_fine=Z2,
        direction=defect,cos_I=cosine[0],cos_R=cosine[1],cos_B=cosine[2],
        min_state=qinfo[0],max_B=qinfo[1],mass=qinfo[2],qmin=qinfo[3],qmax=qinfo[4],
        prefix=length,prefix_gap=diff,res_half=res[0],res_end=res[1],grid_delta=delta)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    archived=[r for r in read(here.parent/'graphs'/'graph_results.csv') if r['d']=='16' and r['tau']=='1']
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        lib=os.path.join(tmp,'march.so')
        subprocess.run(['g++','-O3','-fopenmp-simd','-march=native','-std=c++17','-shared',
                        '-fPIC',str(here/'march.cpp'),'-o',lib],check=True,env=dict(os.environ,TMPDIR=tmp))
        march=ct.CDLL(lib).march
        arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        march.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_double,arr,arr,arr,arr]
        march.restype=ct.c_int
        with ThreadPoolExecutor(max_workers=int(os.environ.get('JOINT_THREADS',2))) as pool:
            rows=[]
            for row in pool.map(sample,cases):
                rows.append(row)
                print(row['law'],row['k'],row['z'],'Z =',row['Z'],flush=True)
    write(here/'far.csv',rows)
