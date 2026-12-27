"""Uncompressed direct L1 for the one-node half-order cancellation example."""
from experiment import *
def compute(j):
    logh=-j*log(10); G=gamma(1.5);c=-.5*log(pi/4)
    hroot=exp(.5*logh)
    N=10**(j-3) if j<=7 else 8
    u=np.zeros((N+1,3));delta=np.zeros((N,3));idx=np.arange(1,N+1,dtype=float)
    w=np.log(idx);inc=np.log1p(1/idx)
    for i in range(N):
        I0=1+hroot*u[i,0]
        q=.5+c/max(3,-.5*logh-log(u[i,2])) if i else .5
        rat=gamma(2-q)*exp((q-.5)*logh);step=hroot*rat
        a=np.exp((1-q)*w[:i])*np.expm1((1-q)*inc[:i])
        base=u[i]-a[::-1]@delta[:i]
        # Scaled (I-1, R, B); S = 1-I-R. All rates and forward transmission are one.
        d=1+step
        t=base[0]-rat;v=base[1]+rat
        u[i+1,0]=(d*t-step*I0*v)/(d*(d+step*I0)+step*step*I0)
        u[i+1,1]=(v+step*u[i+1,0])/d
        u[i+1,2]=(base[2]+rat*I0)/d
        delta[i]=u[i+1]-u[i]
    v=u[1:];disc=np.c_[-v[:,0]-v[:,1],v]
    def sol(m,depth):
        a=Curve('S',0,N,logh,m=m,depth=depth)
        v=a.dense(1,N)[:,[0,2,4]]
        return np.c_[-v[:,0]-v[:,1],v]
    ref=sol(8,110);cross=sol(12,130)
    rows=list(csv.DictReader(open(root/'legacy'/'single8.csv')))
    mp=np.array([[float(row[k]) for k in 'SIRB'] for row in rows if int(row['j'])==j])
    dmp=abs(mp-disc[:8]).max()
    assert dmp<5e-11
    er=np.max(abs(disc-ref),1);er2=np.max(abs(disc-cross),1)
    peak=int(er.argmax()+1)
    assert er2.argmax()+1==peak and peak==(2 if j in [4,5] else 3)
    return dict(j=j,h='1e-'+str(j),range_type='fixed_1e-3' if j<=7 else 'first_8',N=N,E1=er[0],E2=er[1],E3=er[2],E4=er[3],
        nstar=peak,Enorm=max(er),ref_gap=abs(ref-cross).max(),first8_vs_mp=dmp,peak_gap=abs(er[1]-er[2])),np.c_[np.full(N,j),idx,disc,ref,cross,er,er2]
if __name__=='__main__':
    a,b=zip(*(compute(j) for j in [4,5,6,7,8,32,128,512,2048]))
    write_dic('single',a)
    write_rows('single_nodes',['j','n',*[p+'_'+k for p in ('disc','ref','finer') for k in 'SIRB'],'Enorm','Enorm_finer'],np.vstack(b))
