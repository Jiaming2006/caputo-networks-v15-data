// The current order is frozen once per time step. The six stored unknowns
// are the increments relative to the initial state, divided by h^alpha.
// No analytic solution or asymptotic expansion enters this integrator.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
constexpr int D=6, M=512;
struct Kernel {
 int J, lo; double dx;
 alignas(64) double d[M], base[M], F[D][M]{}, powers[8];
 explicit Kernel(double s): dx(s) {
   lo=(int)floor(-39./dx); J=(((int)ceil(4./dx)-lo+8)/8)*8;
   for(int i=0;i<J;i++){
     double r=exp((lo+i)*dx);
     d[i]=-expm1(-r); base[i]=exp(-r)*d[i]/r;
   }
 }
 void history(double q,const double *u,const double *last,double *out) {
   double fac=dx*(1-q)/tgamma(q), r=exp(q*dx);
   double small=fac*exp(lo*dx*q)/(r-1);
   // Generate exp((lo+j)*q*dx) in blocks of 8 geometrically spaced nodes.
   double a[8][D]{}; double b[8]; b[0]=fac*exp(lo*dx*q);
   for(int i=1;i<8;i++) b[i]=b[i-1]*r;
   double step=exp(8*dx*q);
   alignas(64) double S[D][8]{};
   for(int j=0;j<J;j+=8) {
     for(int t=0;t<8;++t) {
       int i=j+t;
       double w=b[t]*base[i], decay=d[i]; b[t]*=step;
       for(int k=0;k<D;k++){
         double newf=F[k][i]+(last[k]-decay*F[k][i]);
         F[k][i]=newf; S[k][t]+=w*newf;
       }
     }
   }
   for(int k=0;k<D;++k){
     double *p=S[k];
     out[k]=small*u[k]+(((p[0]+p[4])+(p[2]+p[6]))+((p[1]+p[5])+(p[3]+p[7])));
   }
 }
};
double order(int law,double b) {
 if(law==3) return .7+.4*b/(1.+2.*b);
 if(b==0) return .5;
 double r=log(2./b);
 return .5+((law==0)?-.09:(law==1)?-.5*log(0.78539816339744830962):-.065+.05*sin(2.*log(r)))/r;
}
}
extern "C" int solve(int law,int k,double z,double c,int N,double dx,int save,double* out,double* info) {
 if(law<0||law>3||N<1||dx<.095||dx>.5||save<0||save>N||c<=0) return 1;
 const double alpha=(law==3)?.7:.5;
 const double logh=-k*log(2.), H=exp(logh*alpha), lambda=1-z*pow(c,-alpha/2)*H;
 Kernel kern(dx);
 double u[D]{}, last[D]{}, hist[D]{}, I0[2]={.4,.1};
 double qmin=alpha,qmax=alpha, minval=1., maxb=0.;
 for(int n=1;n<=N;n++){
   double I[2]={I0[0]+H*u[0],I0[1]+H*u[1]};
   double q=order(law,(H*.5)*(u[4]+u[5]));
   qmin=std::min(qmin,q); qmax=std::max(qmax,q);
   if(!(q>0. && q<1.)) return 2;
   double ratio=tgamma(2-q)*exp(logh*(q-alpha)), delta=H*ratio;
   if(n>1) kern.history(q,u,last,hist);
   for(int i=0;i<2;i++){
     double WI=(i==0?2.:.5)*I[1-i], R=H*u[2+i], B=H*u[4+i];
     double L=lambda*WI/((1.+.2*WI)*(1.+.3*B));
     double a=ratio*(L*(1.-I[i]-R)-I[i])-hist[i], b=ratio*(I[i]-R)-hist[2+i];
     double den=1.+delta, dL=delta*L;
     last[i]=(den*a-dL*b)/((den+dL)*den+dL*delta);
     last[2+i]=(b+delta*last[i])/den;
     last[4+i]=(ratio*(.6*I[i]+.4*WI-B)-hist[4+i])/den;
   }
   for(int i=0;i<D;i++)u[i]+=last[i];
   for(int i=0;i<2;i++){
     double V=I0[i]+H*u[i], R=H*u[2+i], B=H*u[4+i], S=1.-V-R;
     if(!(V>=0 && R>=0 && S>=0 && B>=0 && B<=1.4)) return 3;
     minval=std::min(minval,std::min(std::min(S,V),std::min(R,B)));
     maxb=std::max(maxb,B);
   }
   if(n<=save)memcpy(out+(n-1)*D,u,D*sizeof(double));
   if(n<=2)info[n-1]=H*(u[4]+u[5])*.5;
 }
 info[2]=qmin; info[3]=qmax; info[4]=minval; info[5]=maxb;
 for(int i=0;i<6;i++) info[6+i]=(i<2?I0[i]:0.)+H*u[i];
 return 0;
}
