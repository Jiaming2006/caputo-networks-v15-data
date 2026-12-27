"""Half-order all-index optimum, integer interval certificate with an analytic tail induction.
Run python3 minimax.py independently. Standard library only.
"""
import csv
from pathlib import Path
from math import isqrt
from fractions import Fraction as F
from source.half_order_certificate import B, add, sub, mul, root, machin
if not __debug__: raise RuntimeError('Enable assertions.')
P=machin()
one=(B,B)
def div(x,y):
    assert y[0]>0 and x[0]>=0
    return x[0]*B//y[1],-((-x[1]*B)//y[0])
def pos(x): return x[0]>0
def mag(x): return max(abs(x[0]),abs(x[1]))
def halfsqrt(x):
    assert pos(x)
    return isqrt(x[0]*B),isqrt(x[1]*B)+1
def ratio(x): return str(F(x,B))
G=halfsqrt(P)  # sqrt(pi)/2
N=54
s=[root(i) for i in range(N+1)]
k=[None]+[sub(add(s[i],s[i]),add(s[i-1],s[i+1])) for i in range(1,N)]
assert all(pos(w) for w in k[1:])
# u_j=d_j/G = A_j - B_j x, x=m/P. The solution sequence p_j/G to the renewal equation is
# A_j + m sum_{i=1}^{j-1} A_i by superposition of the impulse solutions at every time.
A=[(0,0),one]; D=[(0,0),one]; S=one
for n in range(2,N+1):
    v=(0,0)
    for i in range(1,n): v=add(v,mul(k[i],A[n-i]))
    A.append(v)
    D.append(sub(s[n],mul(P,S)))
    assert pos(v) and pos(D[n])
    S=add(S,v)
def candidate(j):
    x=div(add(one,A[j]),add(one,D[j]))
    return x,mul(P,x),mul(G,sub(one,x))
x,m,f=candidate(4)
x2,m2,f2=candidate(2)
assert 0<x[0]<=x[1]<B and f[0]>f2[1]
assert all(x[1]<candidate(j)[0][0] for j in range(1,N+1) if j!=4)
u=[sub(A[j],mul(D[j],x)) for j in range(N+1)]
# Independent recurrence for the negative error, exploiting positive residual R_j.
w=[(0,0),sub(one,x)]
a=[sub(s[i+1],s[i]) for i in range(N)]
for n in range(2,N+1):
    rn=(0,0); temp=(0,0)
    for i in range(n): rn=add(rn,mul(a[n-1-i],a[i]))
    rn=sub(rn,P)
    assert pos(rn)
    for i in range(1,n): temp=add(temp,mul(k[i],w[n-i]))
    w.append(sub(temp,mul(x,rn)))
    assert max(w[n][0],u[n][0])<=min(w[n][1],u[n][1])
assert 1000*u[1][0]>32*B and -1000*u[4][1]>32*B
# u4=-u1 is an identity because x=(1+A4)/(1+D4).
assert max(mag(u[j]) for j in range(1,N+1) if j not in (1,4))*1000<32*B
# For n>=55: P R_n=(1/4) integral_0^n (sqrt(s)-linear_interpolant(s)) / (n-s)^(3/2) ds.
# [0,n/2]: unweighted integral bounded by 1/6+3/48. [n/2,n]: i=floor(s)>=n/4 gives
# interpolation error <= n^(-3/2)*min(n-s,1/4); weighted integral <= 2 n^(-3/2).
# a[n-1]>=1/(2 sqrt(n)), x<1. Thus mR_n/a[n-1]<1.33/n<0.032<u1.
# Since sum k_i=1-a[n-1], |u_n|<u1 by induction for all n>=55.
assert F(283,100)**2>8
assert (F(283,100)*(F(1,6)+F(3,48))+2)/2 < F(133,100)
assert F(133,100*(N+1))<F(32,1000)
# The positive-initial-feedback manufactured solution has m=1 and x=1/P.
XM=div(one,P)
uM=[sub(A[j],mul(D[j],XM)) for j in range(N+1)]
assert -100*uM[1][1]>27*B
assert 100*max(mag(ui) for ui in uM[2:])<27*B
assert F(133*B,100*P[0]*(N+1))<F(27,100)
# For x<x4 already u1 is larger. For x>x4 use -u4, strictly increasing because D4>0.
# Therefore uniqueness follows from these two terms alone.
rootdir=Path(__file__).resolve().parent
with (rootdir/'minimax_intervals.csv').open('w',newline='') as out:
    wt=csv.writer(out)
    wt.writerow(['j','A_lo','A_hi','B_lo','B_hi','u_lo','u_hi','denominator'])
    for j in range(1,N+1): wt.writerow([j,*A[j],*D[j],*u[j],B])
with (rootdir/'minimax_constants.csv').open('w',newline='') as out:
    wt=csv.writer(out);wt.writerow(['quantity','lo','hi','denominator','approx'])
    for name,val in [('P',P),('G',G),('x_2',x2),('m_2',m2),('F_2',f2),('x_global',x),('m_global',m),('F_global',f)]:
        wt.writerow([name,*val,B,sum(val)/(2*B)])
        print(name,*val,'/',B,'approximately',sum(val)/(2*B))
print('Certified unique half-order minimizer, equality at j=1,4 only. Analytic tail n>=55.')
