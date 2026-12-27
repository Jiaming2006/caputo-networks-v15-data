"""Independent timings. Print run data to stdout. No writes."""
from methods import (first2,root,ratio,update,zero,debias,J,Profile,
                     np,ln2,log,exp,gamma)
from run import net,read,base
from statistics import median
import sys,platform,timeit,scipy
from pathlib import Path
assert __debug__
print(platform.platform(),sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__)
if Path('/proc/cpuinfo').exists():
    print(next((t for t in Path('/proc/cpuinfo').read_text().splitlines() if t.startswith('model name')),''))
def bench(fn,name,batch):
    fn()
    times=[1e6*u/batch for u in timeit.repeat(fn,repeat=7,number=batch)]
    print(name,'calls',batch,'median_us',round(median(times),6),'samples_us',*[round(t,6) for t in times],flush=True)
r=next(t for t in read(base/'refinement/measurements.csv') if t['tag']=='main_A_16_0_1_0')
b,c,j=[float(r[k]) for k in ('b1','b2','j1')]
a=.5; L=16*ln2; lam=1.
assert abs(j-first2(a,L,lam))<5e-16
assert abs(root(a,L,b,c,j)-root(a,L,b,c,j,bisect=True))<2e-13
fn={'ratio':lambda:ratio(a,L,b,c),
    'one':lambda:update(a,L,b,c,j),
    'zero':lambda:zero(a,L,b,c),
    'deb':lambda:debias(a,L,b,c),
    'inv_brent':lambda:root(a,L,b,c,j),
    'inv_bisection':lambda:root(a,L,b,c,j,bisect=True),
    'j1_two_eliminated':lambda:first2(a,L,lam)}
for name,func in fn.items():bench(func,name,5000)
for d in (2,16,120):
    first=net(d)[-1]
    bench(lambda:first(a,L,lam),f'j1_matrix_d{d}',1000)
for order in (.5,.7):
    n=J(order)
    p=Profile(order,n)
    # Compare entire signed arrays on the same factor range for both orders.
    gap=0.
    for y in np.linspace(.6,1.5,19):
        sL=-log(y)/L
        gap=max(gap,np.max(abs(p.signed(y,sL,'fft')-p.signed(y,sL,'direct'))))
    print('J',n,'max signed difference',gap)
    assert gap<4e-11
    args=(L,0.,1.875,.3/gamma(1-order),.75,.23,root(a,L,b,c,j))
    for key,batch in [('leading',5000),('fft',1000),('direct',300 if n==76 else 8)]:
        bench(lambda:p.predict(*args,key),f'profiles_{n}_{key}',batch)
    bench(lambda:Profile(order,n),f'prepare_{n}',300 if n==76 else 8)
