"""New critical two-scale solves. The early region is a fixed prefix, NOT a full-grid maximum."""
import sys,os,tempfile,subprocess,shutil
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
from compare import save,compare
from math import log
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from estimators import L2
def calculate(work):
    sys.path[:0]=[str(work),str(work/'disc')]
    from reference import Curve
    from short import run
    def job(args):
        l,k=args
        T=2.**(2*k)
        n=76
        def test(m,d,dx):
            Z=T**.25*Curve(l,0.,T,m=m,d=d,depth=114).end[0]
            X=Curve(l,0.,n,-k*L2,m=m,d=d,depth=114)
            Y,F=run(l,k,0.,1.,n,spacing=dx)
            e=Y-X.dense(1,n)
            v=np.max(np.abs(np.c_[e,-e[:,:2]-e[:,2:4]]),axis=1)/.4
            return Z,v,F[:2]
        Z0,v0,b0=test(8,6,.22)
        Z,v,b=test(10,7,.18)
        rec=compare(dict(tag=l+'_'+str(k),group='prefix',law=l,k=k,z=0,c=1,M=b[1]/b[0]-2+2**.5,b1=b[0],b2=b[1],Z=Z,Enorm=v.max()))
        rec.update(peak=v.argmax()+1,Z_check=abs(Z-Z0),prefix_check=max(abs(v0-v)),qerr=rec['qdiff'])
        for name in ('inv','cor','ratio'):
            for t in 'ZE':
                rec[name+t+'abs']=abs(rec[name+t]-rec[t])
        print(l,k,*[round(rec[t],7) for t in ('invZpct','corZpct','invEpct','corEpct')],rec['peak'],flush=True)
        return rec
    with ThreadPoolExecutor(max_workers=3) as pool:
        out=list(pool.map(job,[(l,k) for l in 'AB' for k in (24,32,48,64,96,128,192)]))
    print('refinement Z and prefix',max(r['Z_check'] for r in out),max(r['prefix_check'] for r in out))
    save('prefix',out)
if __name__=='__main__':
    if len(sys.argv)>1:calculate(Path(sys.argv[1]).resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            z=Path(__file__).resolve().parents[1]/'replication'/'Caputo_L1_audit'
            shutil.copytree(z,Path(tmp)/'Caputo_L1_audit')
            work=Path(tmp)/'Caputo_L1_audit'
            subprocess.run(['bash','build.sh'],cwd=work,check=True)
            calculate(work)
