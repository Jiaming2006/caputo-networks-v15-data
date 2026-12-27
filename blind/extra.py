"""Two additional branch tests using the full-history kernel in growtest."""
import argparse, csv, ctypes as ct, itertools, math, os, subprocess, tempfile
from functools import lru_cache
from pathlib import Path
from run import fit, floor_root, independent, indices, select

HERE = Path(__file__).resolve().parent


def build(tmp):
    # Allow the paper's projected trial orders throughout the bisection.
    src = Path(os.getenv('GROW_KERNEL', HERE.parent/'reproduction'/'growtest'/'history.cpp')).read_text()
    for before, after in [
        ('const double r=log(1./b);', 'const double r=max(amp==0.?1.:2.,log(1./b));'),
        ('if(r<2.)return 2;', ''),
        ('if(!(q>=.4 && q<=.6))return 3;',
         'if(amp==0.) q=clamp(q,.2,.8); else if(!(q>=.4 && q<=.6))return 3;')]:
        assert src.count(before)==1
        src = src.replace(before, after)
    kernel = Path(tmp)/'branch.cpp'
    kernel.write_text(src)
    lib = Path(tmp)/'branch.so'
    subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC',
                    '-ffp-contract=off',str(kernel),'-o',str(lib)],check=True)
    solve = ct.CDLL(str(lib)).solve
    solve.argtypes = [ct.c_int]*2+[ct.c_double]*6+[ct.c_void_p]*2
    solve.restype = ct.c_int
    return solve


def experiment(solve, p, M, known, mesh):
    h, L = 2.**-p, p*math.log(2.)
    d = .16 if known else 0.
    r1 = -math.log(.23*math.gamma(1.5)*math.sqrt(h)/(1+math.gamma(1.5)*math.sqrt(h)))
    target = L*(-.10+.16/r1+.04*math.sin(r1)/r1**2)/r1
    @lru_cache(None)
    def mean(n,a=None):
        out = (ct.c_double*9)()
        coeff = (-.10,.16,.04) if a is None else (a,d,0.)
        status = solve(n,n,h,1.,*coeff,mesh,out,None)
        if status: raise RuntimeError((status,n,a))
        return out[4]
    pairs = {}
    for k in range(2,math.floor(math.log(L))+1):
        if known:
            pairs[k] = (min(M,max(2,floor_root(1 << (p*(k-1)),k))),None)
        else:
            pairs[k] = indices(p,M,k)
            assert pairs[k][1] < M
    rows = sorted({u for pair in pairs.values() for u in pair if u is not None})
    assert len(rows)==2
    base = min(math.sqrt(h*M),h**.125) if known else math.sqrt(h*M**.75)
    answers=[]
    for A in ([0,1,16,32] if known else [0,.01,1]):
        rad = A*base/L**2
        for signs in itertools.product((-1,1) if A else (0,),repeat=len(rows)):
            obs={u:mean(u)+e*rad for u,e in zip(rows,signs)}
            a={u:fit(mean,u,obs[u],L) for u in rows}
            if None in a.values(): raise RuntimeError('missing bracket')
            estimates={}
            for k,(i,j) in pairs.items():
                if known: psi=a[i]+d/r1
                else:
                    Ri,Rj = .5*(L-math.log(i)),.5*(L-math.log(j))
                    w=Ri*(r1-Rj)/(r1*(Ri-Rj))
                    psi=w*a[i]+(1-w)*a[j]
                estimates[k]=L*psi/r1
            K=select(estimates,L)
            answers.append(dict(p=p,M=M,known=int(known),row1=rows[0],row2=rows[1],
                                A=A,epsilon=rad,e1=signs[0],e2=signs[1],K=K,
                                true_s=target,s2=estimates[2],s3=estimates.get(3,''),
                                first_error=L**2*abs(estimates[2]-target),
                                selected_error=L**2*abs(estimates[K]-target),
                                b1=mean(rows[0]),b2=mean(rows[1])))
    return answers


def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    opt=parser.parse_args()
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        solve=build(tmp)
        for p,M,known in ((12,640,False),(14,1792,False),(30,65536,True)):
            coarse=experiment(solve,p,M,known,.30)
            fine=experiment(solve,p,M,known,.22)
            if not known:
                exact = independent(p,M)*2.**(-p/2)
                diff=max(abs(exact[fine[0]['row'+u]-1]-fine[0]['b'+u]) for u in ('1','2'))
                assert diff < 1.e-14
            for a,b in zip(coarse,fine,strict=True):
                for key in ('s2','s3','K'): assert a[key]==b[key]
                b['mesh_gap']=max(abs(a[k]-b[k]) for k in ('b1','b2'))
                b['direct_gap']='' if known else diff
                results.append(b)
    path=HERE/'extra.csv'
    if opt.write:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
    else:
        with path.open() as f:
            for a,b in zip(csv.DictReader(f),results,strict=True):
                for k,v in b.items():
                    if isinstance(v,float):
                        assert math.isclose(float(a[k]),v,rel_tol=1e-10,abs_tol=2e-14)
                    else: assert str(v)==a[k]
    print(len(results),'cases, maximum quadrature difference in clean means',
          max(t['mesh_gap'] for t in results))


if __name__=='__main__':
    main()
