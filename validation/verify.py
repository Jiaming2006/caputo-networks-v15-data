"""Independent checks for the stored numerical experiments.
Run 'python3 -B verify.py ../reproduction' in an output directory.
Dependencies: NumPy, SciPy, pandas. No manuscript code is imported or executed.
Two- and 16-node initial observations, j=6 histories and fits are recomputed.
Continuous reference values and long-record j>6 fits are read from supplied CSV.
"""
import sys, math
from pathlib import Path
from math import gamma, log, sqrt, exp, sin, cos, pi, ceil
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import digamma as psi, loggamma
from scipy.integrate import quad
from scipy.linalg import eig

base = Path(sys.argv[1])
read = lambda name: pd.read_csv(base/name,float_precision='round_trip')
alpha,p = .5,.25
G,A = gamma(2-alpha), gamma(1+alpha)
P = G*A
Euler = np.euler_gamma
J = 76
n = np.arange(1,J+1)
x = np.r_[0.,n]
kern = -np.diff(np.sqrt(x),n=2)
dk = np.diff(np.sqrt(x)*np.log(np.maximum(1,x)),n=2)
a = np.ones(J)
for i in range(1,J):
    a[i] = kern[:i] @ a[:i][::-1]
S = np.r_[0.,a.cumsum()[:-1]]
B = n**alpha-P*S
f = (1+a)/(1+B)
def report(label,*xs):
    print(label, *('%.12g'%x for x in xs))
report('1. u2(P), u3(P), G|u3(P)|, m*, G chi, m_dagger, G(1-x4), argmin',a[1]-B[1],a[2]-B[2],G*abs(a[2]-B[2]),P*f[1],G*(1-f[1]),P*f.min(),G*(1-f[3]),1+np.argmin(f))
def net(d):
    if d == 2:
        W = np.array([[0.,2],[.5,0]])
        I0 = np.array([.4,.1])
        QW = W
    else:
        i,j = np.indices((d,d))
        U=(7+(5*i+1)%7)*(4+(13*i+7*j+3*i*j)%23)*(i!=j)
        W=d*U/U.sum()
        QW=(.65+.07*((7*i+2)%11))*W
        I0=.06+.012*((3*np.arange(d)+4)%13)
    H=.6*np.eye(d)+.4*W
    eigvals,left,right=eig(QW,left=True,right=True)
    e=np.argmax(eigvals.real)
    F=QW/eigvals[e].real
    v=right[:,e].real.copy()
    v/=v[np.argmax(abs(v))]
    w=left[:,e].real.copy()
    w/=w@v
    j0=(H@I0).mean()
    C=(w@I0)/gamma(1-alpha)
    K=(w*v)@(2*v+.2*(W@v)+.3*(H@v))
    return W,H,F,I0,j0,C,K,(H@v).mean()
nets = {d:net(d) for d in [2,16]}
j0,C,K,bv = nets[2][4:]
beta=G*j0
def magnitude(z,m,d=2):
    c,k=nets[d][5:7]
    return (sqrt(z*z+4*k*c*m*m)-z)/(2*k)
def solve(N,h,lam,order,d=2):
    W,H,F,I0 = nets[d][:4]
    # Work with I,R,B. Recover S from mass and eliminate R from the I equation.
    y = np.zeros((N+1,3,d))
    y[0,0] = I0
    dy = np.zeros((N,3*d))
    for i in range(1,N+1):
        I,R,B0 = y[i-1]
        q=alpha if i==1 else order(B0.mean())
        D=gamma(2-q)*h**q
        hist=y[i-1].copy()
        # Original increment convolution, no convex-history update or compression.
        lag=np.arange(i,0,-1,dtype=float)
        hist+=(np.diff(lag**(1-q))@dy[:i-1]).reshape(3,d)
        hi,hr,hb=hist
        r=lam*(F@I)/((1+.2*(W@I))*(1+.3*B0))
        ii=((1+D)*hi+D*r*(1+D-hr))/((1+D)**2+D*r*(1+2*D))
        y[i] = [ii,(hr+D*ii)/(1+D),(hb+D*(H@I))/(1+D)]
        dy[i-1]=(y[i]-y[i-1]).ravel()
    return y[1:,2].mean(axis=1), (H@y[1,0]).mean()
def phi(name,b):
    r=log(2/b)
    return .5+dict(A=-.09,B=-log(pi/4)/2,C=-.065+.05*sin(2*log(r)))[name]/r
def estimates(L,b1,b2,j1):
    x=exp(-alpha*L)
    ratio=b2/b1-kern[0]
    q0=alpha-log(ratio)/L
    def factor(q,j):
        return (b2-(2-2**(1-q))*b1)/(x*(j-b2)*gamma(2-q))
    s=brentq(lambda u: exp(-u)-factor(alpha+u/L,j1),-.30,.30,xtol=1.e-15)
    return dict(ratio=ratio,inv=exp(-s),one=factor(q0,j1),zero=factor(q0,b1*(1+1/(G*x))),
                deb=ratio+log(ratio)/L*(dk[0]-ratio*psi(2-alpha)))
for law in 'AB':
    (b1,b2),j1=solve(2,2**-24,1,lambda b:phi(law,b))
    m=estimates(24*log(2),b1,b2,j1)['ratio']
    report('2. '+law+' b1, b2, ratio, Z',b1,b2,m,magnitude(0,m))
cancel=[]
for m in [.8,1,1.2]:
    d=m/(kern[0]+m)
    z=-2*sqrt(K*C)*m*(1-d)/sqrt(d*(2-d))
    amp=magnitude(z,m)
    cancel.append(abs(2*C*m*m/amp/(2*K*amp+z)-d))
report('3. Max cancellation residual',max(cancel))
c,c1=-.10,.16
for z in [1,-1]:
    m=exp(-c/alpha)
    Ac=magnitude(z,m)
    B0=C*m*m/(2*K*Ac+z)*(c*psi(1-alpha)-(c*log(bv*Ac)+c1)/p)
    vals=[]
    for k in [36,72,144]:
        L=k*log(2)
        r1=alpha*L-log(beta/(1+G*exp(-alpha*L)))
        u=(c+c1/r1)/r1
        def res(y):
            return K*y*y+z*y-C*gamma(1-alpha)/gamma(1-alpha-u)*exp(-u*(log(bv*y)+r1)/p)
        y=brentq(res,Ac/2,2*Ac,xtol=1.e-15)
        vals.append(exp((log(bv*y)+r1)/p-2*L))
    report('4. z=%+d theta_inf, -B/Ac, theta_36,72,144'%z,(bv*Ac/beta)**(1/p),-B0/Ac,*vals)
om=2*pi/log(2)
Amp=magnitude(0,1)
gZ=-C*(1-cos(om*log(beta/(bv*Amp))))/(p*2*K*Amp)
# Beta identity avoids quadrature of a log-periodic endpoint singularity.
bfunc=np.exp(1j*om*log(P)+loggamma(1-1j*om*alpha)+loggamma(alpha)-loggamma(1+alpha-1j*om*alpha))
gE=-(1/alpha-bfunc.real)/(alpha*gamma(alpha))
report('5a. H.9 gaps',gZ,gE)
H=lambda u:.02*max(0.,1-((u-2.35)/.65)**2)**8
m=exp(-.04)
Amp=magnitude(1,m)
ac=-log(j0*m/A)
gZ=-C*m*m*H(-log(bv*Amp))/(p*(2*K*Amp+1))
gE=-m*quad(lambda v:H(ac+alpha*v)*exp(-v)*(1-exp(-v))**(alpha-1),(1.70-ac)/alpha,(3.-ac)/alpha,epsabs=1.e-14)[0]/(alpha*gamma(alpha))
report('5b. I.10 gaps',gZ,gE)
def correction(m):
    cj=G*(a+m*S)
    t=np.zeros(J)
    for i in range(1,J):
        t[i]=kern[:i]@t[:i][::-1]+dk[:i]@cj[:i][::-1]-G*m*(psi(2-alpha)+log(cj[i-1]/G)/alpha)
    return t
def conv(m):
    mul=lambda x,y:np.convolve(x,y)[:J]
    H=mul(a,np.r_[0.,dk])
    return G*mul(H,a)+m*G*(mul(H,S)-psi(2-alpha)*S)-G*m/alpha*mul(a,np.r_[0.,np.log(a[:-1]+m*S[:-1])])
report('6. Max reciprocal Gamma, analytic bound, convolution check (m=.8,1,1.2; J=30)', 1/gamma(brentq(psi,1,2)),exp(psi(1.5)**2)/gamma(1.5),max(abs(correction(m)-conv(m))[:30].max() for m in [.8,1,1.2]))
report('7. Gains',*(.4*G*S[np.array([2,4,8,16])-1]))
def predict(L,m,z=1,d=2):
    j,c,k,b=nets[d][4:]
    Z=magnitude(z,m,d)
    em=G*(a+m*S)-m*n**alpha/A
    tm=correction(m)-m*n**alpha/A*(Euler-log(m/P)/alpha)
    zm=c*m*m/(2*k*Z+z)*(psi(1-alpha)-2/alpha*log(b*Z/(G*j)))
    return np.array([Z,abs(em).max(),Z-zm*log(m)/L,abs(em-tm*log(m)/L).max()])
def lawfit(a,d,amp):
    def law(b):
        r=max(2.,-log(b))
        return alpha+(a+d/r+amp*sin(r)/r**2)/r
    return law
j=6
M=2**j
h=M**-2
L=-log(h)
lam=1-1/M
obs,_=solve(M,h,lam,lawfit(c,c1,.04))
r1=-log(obs[0])
s0=L*(lawfit(c,c1,.04)(obs[0])-alpha)
t=M*h
eps=.01*t**alpha/L**2
targets=read('growtest/targets.csv')
tgt=targets[targets.j==6].iloc[-1]
rows=[]
for sign in [-1,0,1]:
    y=obs[-1]+sign*eps
    def residual(a0):
        return solve(M,h,lam,lawfit(a0,c1,0.))[0][-1]-y
    afit=brentq(residual,-.12,.12,xtol=1.e-15)
    slope=j0*h**alpha*G*S[M-1]
    v0=(y-j0*h**alpha*G*a[M-1])/slope
    v1=v0-residual(-alpha*log(v0))/slope
    U=log(y)/(-log(t)-Euler)*log(A*y/(j0*t**alpha))
    for method,f in [('fit',afit),('H2',-alpha*log(v1)),('H3',U+c1/log(y))]:
        shat=L/r1*(f+c1/r1)
        _,_,Z,E=predict(L,exp(-shat))
        rows.append(dict(method=method,sign=sign,s=s0,shat=shat,abs_s=abs(s0-shat),scaled_s=L**2*abs(s0-shat),E_ref=tgt.E,Epred=E,abs_E=abs(E-tgt.E),pct_E=100*abs(E/tgt.E-1),abs_Z=abs(Z-tgt.Z)))
df=pd.DataFrame(rows)
df.to_csv('j6.csv',index=False)
print('8. j=6, known c1, maxima over signs')
print(df.groupby('method')[['abs_s','scaled_s','abs_E','pct_E','abs_Z']].max().to_string())
report('8. Direct b1,b2,b8,b64',obs[0],obs[1],obs[7],obs[-1])

# Recreate all five predictors using newly solved means. Continuous and full/partial
# scan targets are in the archive. Treat the 9 overlapping settings separately.
raw=read('refinement/measurements.csv')
raw=raw.loc[raw.group.isin(['main','extended','window','matched']) & raw.law.isin(list('ABC'))].copy()
raw['d']=2
raw['design']=np.where(raw.group=='matched','matched','primary')
raw.loc[raw.group=='window','design']='dense'
ov=raw.loc[(raw.group=='main') & (raw.k==16)].copy()
ov['design']='dense'
joint=read('joint/joint.csv')
joint['c']=1.
joint['design']='joint'
joint['d']=16
joint['tag']=joint.apply(lambda x:f'joint_16_{x.law}_{x.k}_{x.z:.1f}_',axis=1)
cases=pd.concat([raw,ov,joint],ignore_index=True)
assert len(cases)==324
rawrec=read('benchmark/results.csv')
rec=rawrec[rawrec.group.isin(['primary','dense','matched','joint']) & rawrec.law.isin(list('ABC'))].set_index(['group','tag','method'])
assert len(rec)==1620 and rec.index.is_unique
errors=[]
discrep=[]
fback=0.
for r in cases.itertuples():
    h=2.**(-r.k)
    L=-log(h)
    lam=1.-r.z*(r.c*h**(-2))**(-p)
    (b1,b2),j1=solve(2,h,lam,lambda b:phi(r.law,b),r.d)
    fback=max(fback,abs(b1-r.b1),abs(b2-r.b2))
    for method,m in estimates(L,b1,b2,j1).items():
        Z,E,Zc,Ec=predict(L,m,r.z,r.d)
        if r.law=='C':
            Zc=Ec=float('nan') # first logarithmic correction unavailable
        data=dict(Zpct=100*abs(Z/r.Z-1),Epct=100*abs(E/r.E-1),Zcorrpct=100*abs(Zc/r.Z-1),Ecorrpct=100*abs(Ec/r.E-1))
        original=rec.loc[(r.design,r.tag,method)]
        discrep.append(max(abs(val-original[key]) for key,val in data.items() if np.isfinite(val)))
        errors.append(dict(tag=r.tag,design=r.design,k=r.k,law=r.law,z=r.z,theta=r.c,method=method,**data))
report('Max abs b discrepancy, max percentage point discrepancy',fback,max(discrep))
assert fback<3.e-15 and max(discrep)<1.e-8
err=pd.DataFrame(errors)
summary=[]
metrics=['Zpct','Epct','Zcorrpct','Ecorrpct']
for (design,method),s in err.groupby(['design','method']):
    for laws in ['ABC','AB','A','B']:
        group=s[s.law.isin(list(laws))]
        for label,subset in [('all',group),('k<=10',group[group.k<=10]),('k>=12',group[group.k>=12])]:
            if not len(subset) or (label!='all' and design!='primary'):
                continue
            t=dict(design=design,method=method,laws=laws,mesh=label,N=len(subset))
            for metric in metrics:
                if laws=='ABC' and 'corr' in metric: continue
                t[metric]=subset[metric].median()
                t['max_'+metric]=subset[metric].max()
            if laws!='ABC':
                t['winsZ']=int((subset.Zcorrpct<subset.Zpct).sum())
                t['winsE']=int((subset.Ecorrpct<subset.Epct).sum())
                t['winsZE']=int(((subset.Ecorrpct<subset.Epct)&(subset.Zcorrpct<subset.Zpct)).sum())
            summary.append(t)
summary=pd.DataFrame(summary)
summary.to_csv('groups.csv',index=False)
print('Grouped relative deviations in % and paired improvements for the explicit update')
print(summary.query("method=='one' and (laws=='AB' or design=='primary')").to_string(index=False))
# Noise-free versus sign corners of the growing-record fits.
fits=read('growtest/results.csv')
checks=read('growtest/checks.csv')
transfer=read('growtest/transfer.csv')
fits=pd.concat([fits,transfer[transfer.method=='second_update']],ignore_index=True)
scale=[]
for j in sorted(fits.j.unique()):
    z=checks[checks.j==j].iloc[0]
    tgt=targets[targets.j==j].iloc[-1]
    L=z.L
    r1=-log(z.b1)
    Rk=-.5*log(z.k*z.h)
    RM=-.5*log(z.M*z.h)
    wk=(1/r1-1/RM)/(1/Rk-1/RM)
    for method in ['extrapolate','second_invert','last_only','known_c1','second_update','second_ratio']:
        test=fits[(fits.j==j)&(fits.method==method)]
        if test.empty:continue
        arr=[]
        for r in test.itertuples():
            if method=='extrapolate':
                shat=L/r1*(wk*r.cfit_k+(1-wk)*r.cfit_M)
            elif method=='known_c1':
                shat=L/r1*(r.cfit_M+c1/r1)
            elif method=='last_only':
                shat=L/r1*r.cfit_M
            else:
                fac=estimates(L,z.b1,z.b2+r.sign_2*z.epsk,z.j1)
                shat=-log(fac[dict(second_invert='inv',second_ratio='ratio',second_update='one')[method]])
            assert abs(r.s_hat-shat)<1.e-11
            _,_,Z,E=predict(L,exp(-shat))
            ref=transfer[(transfer.j==j)&(transfer.method==method)&(transfer.sign_k==r.sign_k)&(transfer.sign_M==r.sign_M)&(transfer.sign_2==r.sign_2)].iloc[0]
            assert abs(ref.Z_pred-Z)+abs(ref.E_pred-E)<2.e-11
            arr.append([0 if r.sign_k==r.sign_M==r.sign_2==0 else 1,shat-L*(lawfit(c,c1,.04)(z.b1)-alpha),Z-tgt.Z,E-tgt.E])
        arr=np.array(arr)
        zero=arr[arr[:,0]==0][0,1:]
        corner=arr[arr[:,0]>0,1:]
        t=dict(j=j,method=method,n_target=tgt.n,scan='full' if j<=10 else 'prefix',weight_k=wk if method=='extrapolate' else None)
        for name,vec in [('clean',abs(zero)),('corner',abs(corner).max(axis=0)),('change',abs(corner-zero).max(axis=0))]:
            t[name+'_L2s']=vec[0]*L**2
            t[name+'_absZ']=vec[1]
            t[name+'_absE']=vec[2]
        scale.append(t)
scale=pd.DataFrame(scale)
scale.to_csv('bias.csv',index=False)
print('Noise separation')
print(scale[scale.j==18].to_string(index=False))
# Extra experiment. Test a less restrictive sufficient condition K_L<=M^(3/4),
# retaining the original noise radius and changing only the first row of H.3.
from itertools import product
cut=[]
for j in range(6,25,2):
    M=2**j
    k=math.isqrt(M)
    h=M**-2
    L=-log(h)
    kl=ceil(L**(2/(alpha+.4)))
    i=max(k,kl)
    cut.append(dict(j=j,M=M,k=k,K=kl,K2=kl**2,known=M>=kl,
                    original=M>=kl**2,relaxed=kl<=M**.75,i_new=i))
pd.DataFrame(cut).to_csv('cutoffs.csv',index=False)
experiment=[]
for line in cut:
    j=line['j']
    if not line['relaxed'] or j>18: continue
    M=line['M']
    k=line['k']
    h=M**-2
    L=-log(h)
    check=checks[checks.j==j].iloc[0]
    tgt=targets[targets.j==j].iloc[-1]
    eps=.01*(k*h)**alpha/L**2
    obs,_=solve(line['i_new'],h,1-1/M,lawfit(c,c1,.04))
    assert abs(obs[k-1]-check.bk)<1.e-14
    r1=-log(obs[0])
    s0=L*(lawfit(c,c1,.04)(obs[0])-alpha)
    for i in [k,line['i_new']]:
        traj=[]
        for si,sm in [(-1,-1),(-1,1),(1,-1),(1,1),(0,0)]:
            def pair(v,t):
                r=-log(v)
                U=-r/(-log(t)-Euler)*log(A*v/(j0*t**alpha))
                return 1/r,U
            x1,u1=pair(obs[i-1]+si*eps,i*h)
            x2,u2=pair(check.bM+sm*eps,M*h)
            w=(1/r1-x2)/(x1-x2)
            shat=L/r1*(w*u1+(1-w)*u2)
            _,_,Z,E=predict(L,exp(-shat))
            traj.append([abs(s0-shat)*L**2,abs(Z-tgt.Z),abs(E-tgt.E),abs(w)])
        worst=np.max(traj[:4],axis=0)
        experiment.append(dict(j=j,M=M,i=i,epsilon=eps,first_mean=obs[i-1],last_mean=check.bM,
                               clean_L2s=traj[-1][0],corner_L2s=worst[0],corner_absZ=worst[1],
                               corner_absEprefix=worst[2],max_abs_weight=worst[3]))
experiment=pd.DataFrame(experiment)
experiment.to_csv('laterows.csv',index=False)
print('Supplemental H.3 checks')
print(experiment.to_string(index=False))
