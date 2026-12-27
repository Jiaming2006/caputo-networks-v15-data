"""Independent adversarial checks. Only Python's standard library is needed.
The comparison at start-up uses the analytic first term of the continuous solution,
not an exactly computed continuous trajectory. Run without -O.
"""
import math as m
import csv
from pathlib import Path
L = Path(__file__).resolve().parent
def output(name,header,data):
    with (L/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(data)

def sign_checks():
    rows=[]
    for i in range(1,1000):
        a=i/1000
        G=m.gamma(2-a)
        A=m.gamma(1+a)
        k=2-2**(1-a)
        gap1=1-G*A
        gap2=2**a-k-G*A
        assert min(gap1,gap2)>0
        rows.append([a,gap1,gap2])
    print("D4 positive gaps:",len(rows),"orders. Min on test grid:", min(r[1] for r in rows),min(r[2] for r in rows))
    output("strict_gaps.csv",["order","gap_at_1","gap_at_2"],rows)

def power_initial():
    # One node I0=1, S0=R0=B0=0, g=xi=eta=delta=F=1 and a=kappa=mu=0.
    # At n=1, S1=r R1, R1=r I1, I1=1/(1+r+r^2), r=Delta/(1+Delta).
    rows=[]
    for a in [.2,.5,.8]:
        G=m.gamma(2-a)
        A=m.gamma(1+a)
        ell=-a*m.log(G*A)
        k=2-2**(1-a)
        limit=G*(k+G*A-2**a)
        assert limit<0 and 0<a<a+ell/3<1
        for z in (4,8,16,32,64,128,256):
            h=10.**(-z)
            d=G*h**a
            b1=d/(1+d)
            I1=1/(1+b1+b1*b1)
            q2=a+ell/max(3.,-m.log(b1))
            d2=m.gamma(2-q2)*h**q2
            b2=((2-2**(1-q2))*b1+d2*I1)/(1+d2)
            y1,y2=b1/h**a,b2/h**a
            rows.append([a,ell,z,y1,y2,y1-G,y2-2**a*G,limit])
        assert m.isclose(y1,G,rel_tol=1e-12)
        assert abs(rows[-1][-2]-limit)<.002 and rows[-1][-2]<0
        print("Order, ell, scaled deviations from leading terms, limit:", a,ell,*rows[-1][-3:])
    output("cancellation.csv",["order","ell","minus_log10_h","b1_scaled","b2_scaled","diff1_vs_leading","diff2_vs_leading","diff2_limit"],rows)

def long_step():
    rows=[]
    for z in (2,4,8,16,32,64):
        # alpha=1/2, h=T. Compute the original 3-by-3 update by elimination.
        t=10.**z
        d=m.gamma(1.5)*m.sqrt(t)
        r=d/(1+d)
        i=1/(1+r+r*r)
        s=i*r*r
        b=r
        assert abs(s+i+i*r-1)<1e-14
        rows.append([t,i,b,t**.25*i])
    assert rows[-1][-1]>1.e12 and abs(rows[-1][1]-1./3)<1.e-14
    output("unbounded_step.csv",["T_equals_h","I1","B1","scaled_I1"],rows)
    print("Unbounded h, final row:",rows[-1])

def jump_conditions():
    a,theta,tau,eps=.75,.25,.01,.001
    x=tau**a/m.gamma(1+a)
    y=tau**(a-theta)/m.gamma(1+a-theta)
    assert 2*x<.5 and y<.5 and eps<x/2
    print("Jump check 2x, y, x/2:",2*x,y,x/2)

if __name__=="__main__":
    if not __debug__: raise RuntimeError('Enable assertions by running Python without -O')
    sign_checks()
    power_initial()
    long_step()
    jump_conditions()

