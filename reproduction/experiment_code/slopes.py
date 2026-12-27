"""Test the two smooth laws with arbitrary precision and exact L1 startup weights."""
import mpmath as mp
from pathlib import Path
import csv
here=Path(__file__).resolve().parent
def metrics(k,law,dps):
    with mp.workdps(dps):
        m=mp.mpf
        h=mp.power(2,-k)
        alpha=m('.94')
        W=mp.matrix([[0,2],[m('.5'),0]])
        G=m('.6')*mp.eye(2)+m('.4')*W
        S=mp.matrix(['0.6','0.9'])
        I=mp.matrix(['0.4','0.1'])
        B=mp.matrix(2,1)
        R=mp.matrix(2,1)
        X=mp.matrix([[S[j],I[j],R[j]] for j in range(2)])
        def mean(x):return (x[0]+x[1])/2
        def order(b):
            if law=='R':return m('.70')+m('.24')*m('.12')/(m('.12')+b)
            return m('.70')+m('.24')*(m('.55')*mp.exp(-b/m('.045'))+m('.45')*mp.exp(-b/m('.32')))
        slope=mp.diff(order,0)
        j0=mean(G*I)
        g=mp.gamma(2-alpha)
        k1=2-2**(1-alpha)
        bv=g*j0
        di=mp.matrix([S[j]*(W*I)[j]/(1+m('.2')*(W*I)[j])-I[j] for j in range(2)])
        J=mean(G*di)
        first=mp.matrix(2,3)
        for j in range(2):
            wi=(W*I)[j]
            l=wi/(1+m('.2')*wi)
            M=mp.matrix([[l,0,-1],[-l,1,0],[0,-1,1]])
            d=g*h**alpha
            u=mp.lu_solve(mp.eye(3)+d*M,X[j,:].T)
            first[j,:]=u.T
        B1=(B+d*G*I)/(1+d)
        b1=mean(B1)
        q=order(b1)
        d2=mp.gamma(2-q)*h**q
        # Solve the original increment equation for each B component.
        a1=2**(1-q)-1
        force=G*first[:,1]
        B2=mp.matrix([mp.findroot(lambda x:(x-B1[j]+a1*(B1[j]-B[j]))/d2-force[j]+x,B1[j])
                      for j in range(2)])
        b2=mean(B2)
        M=b2/b1-k1
        L=-mp.log(h)
        simple=(1-M)/(bv*h**alpha*L)
        adjusted=((M-1)/h**alpha-g*(J/j0-k1))/(bv*(mp.log(2)*2**(1-alpha)-mp.digamma(2-alpha)-L))
        return dict(b1=b1,b2=b2,q=q,M=M,j0=j0,J=J,slope=slope,simple=simple,adjusted=adjusted,
                    simple_error=abs(simple-slope),adjusted_error=abs(adjusted-slope))
def main():
    rows=[]
    for k in (8,12,16,20,24):
        for law in 'RE':
            r=metrics(k,law,85)
            u=metrics(k,law,55)
            assert max(abs(r[field]-u[field]) for field in r)<1e-40
            rows.append(dict(k=k,law=law,**{field:mp.nstr(x,35) for field,x in r.items()}))
    with (here/'slopes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader();writer.writerows(rows)
    print('Two-precision startup comparisons passed.')
if __name__=='__main__':main()
