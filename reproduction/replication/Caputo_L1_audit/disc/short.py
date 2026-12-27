"""L1 trajectories. Run build.sh before importing."""
import ctypes as ct
import numpy as np
from pathlib import Path
_solve=ct.CDLL(str(Path(__file__).resolve().with_name('libcaputo.so'))).solve
_dptr=np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_solve.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_double,ct.c_int,_dptr,_dptr]
_solve.restype=ct.c_int

def run(law,k,z,c,N,spacing=.28,save=None):
    """Return scaled states and diagnostics; save is number of initial states kept."""
    if save is None: save=N
    out=np.empty((save,6)); info=np.full(12,np.nan)
    code=_solve('ABCD'.index(law),k,z,c,N,spacing,save,out,info)
    if code or not np.isfinite(info[1:]).all() and N>1:
        raise RuntimeError(('invalid configuration/state',code,law,k,z,c,N,spacing))
    return out,info

def simulate(law,k,z,c,N,spacing=.28):
    """Rows n=1..N, columns I1,I2,R1,R2,B1,B2, each (X^n-X^0)/h^alpha."""
    return run(law,k,z,c,N,spacing)[0]

if __name__=='__main__':
    from time import perf_counter
    for k in [6,8,20,200]:
        for law in 'ABCD':
            N=min(2**k,1048576); start=perf_counter()
            v,info=run(law,k,0.,1.,N)
            print(k,law,'%.3f'%float(perf_counter()-start),info[1]/info[0]-(2-2**(1-(.7 if law=='D' else .5))),info[0],info[1])
