// Full-history L1 for d=16 or d=120, all four compartments retained.
// The caller supplies the graph, the spectral normalization and the initial state.
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstring>
using namespace std;
extern "C" int march(int d,int N,double tau,double dx,int rational,double lam,
 const double* W,const double* Qrho,double* path,double* audit) {
 const int D=4*d;
 const int lo=(int)floor(-39./dx),hi=lo+8*((int(ceil(4./dx))-lo+8)/8)-1,J=hi-lo+1;
 vector<double> past(J*D), residue(D), inc(D), base(J), decay(J);
 for(int j=0;j<J;j++){
    double u=exp((lo+j)*dx);
    decay[j]=exp(-u);base[j]=decay[j]*(-expm1(-u))/u;
 }
 double minval=1, maxb=0, maxmass=0,qmin=1,qmax=0,maxawi=0;
 for(int n=1;n<=N;n++){
    double *x=path+(n-1)*D,*y=x+D;
    double b=accumulate(x+3*d,x+4*d,0.)/d;
    double q=rational ? (.70+.24*.12/(.12+b)) : (b<=0?.5:.5-.09/log(2./b));
    if(!(q>0. && q<1.))return 1;
    qmin=min(qmin,q);qmax=max(qmax,q);
    double dt=tgamma(2.-q)*pow(tau,q), den=1.+dt;
    double ratio=exp(dx*q), v=dx*(1-q)/tgamma(q)*exp(lo*dx*q);
    double tail=v/expm1(dx*q);
    for(int i=0;i<D;i++)residue[i]=tail*(x[i]-path[i]);
    if(n>1)for(int j=0;j<J;j++){
       double* m=past.data()+j*D;
       double r=decay[j],w=v*base[j];v*=ratio;
       #pragma omp simd
       for(int i=0;i<D;i++){
          m[i]=r*m[i]+inc[i];
          residue[i]+=w*m[i];
       }
    }
    for(int i=0;i<d;i++){
       double wi=0.;
       #pragma omp simd reduction(+:wi)
       for(int j=0;j<d;j++)wi+=W[i*d+j]*x[d+j];
       maxawi=max(maxawi,.2*wi);
       double l=lam*Qrho[i]*wi/((1.+.2*wi)*(1.+.3*x[3*d+i]));
       double a=dt*(-l*x[i]+x[2*d+i])-residue[i];
       double c=dt*(l*x[i]-x[d+i])-residue[d+i];
       double e=dt*(x[d+i]-x[2*d+i])-residue[2*d+i];
       double t=dt/den;
       inc[i]=(a+t*(e+t*c))/(1.+dt*l*(1.-t*t));
       inc[d+i]=(c+dt*l*inc[i])/den;
       inc[2*d+i]=(e+dt*inc[d+i])/den;
       inc[3*d+i]=(dt*(.6*x[d+i]+.4*wi-x[3*d+i])-residue[3*d+i])/den;
    }
    for(int i=0;i<D;i++){
       y[i]=x[i]+inc[i];
       if(!(y[i]>=0.))return 2;
       minval=min(minval,y[i]);
    }
    for(int i=0;i<d;i++){
       maxb=max(maxb,y[3*d+i]);
       maxmass=max(maxmass,abs(y[i]+y[d+i]+y[2*d+i]-1.));
    }
 }
 audit[0]=minval;audit[1]=maxb;audit[2]=maxmass;audit[3]=qmin;audit[4]=qmax;audit[5]=maxawi;
 return 0;
}
