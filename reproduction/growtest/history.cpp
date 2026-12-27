// Increment solve following joint/march.cpp. This file is standalone.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
using State=array<double,8>;

extern "C" int solve(int N,int k,double h,double lambda,double c,double c1,
                     double amp,double mesh,double *out,double *path){
    const int lo=int(floor(-42./mesh)),len=int(ceil(4./mesh))-lo+1;
    vector<double> decay(len),base(len);
    vector<State> past(len,State{});
    for(int j=0;j<len;j++){
        const double v=exp((lo+j)*mesh);
        decay[j]=exp(-v);
        base[j]=decay[j]*(-expm1(-v))/v;
    }
    const State initial={.6,.9,.4,.1,0.,0.,0.,0.};
    State x=initial,inc{},res{};
    if(path)copy(x.begin(),x.end(),path);
    double mass=0.,minq=1.,maxq=0.,maxb=0.;
    for(int n=1;n<=N;n++){
        const double b=(x[6]+x[7])/2;
        double q=.5;
        if(n>1){
            if(!(b>0.))return 1;
            const double r=log(1./b);
            if(r<2.)return 2; // verify the constant extension is never used
            q+=(c+(c1+amp*sin(r)/r)/r)/r;
        }
        if(!(q>=.4 && q<=.6))return 3;
        minq=min(minq,q); maxq=max(maxq,q);
        double weight=mesh*(1.-q)/tgamma(q)*exp(lo*mesh*q);
        const double tail=weight/expm1(mesh*q),ratio=exp(mesh*q);
        for(int i=0;i<8;i++)res[i]=tail*(x[i]-initial[i]);
        if(n>1)for(int j=0;j<len;j++){
            const double a=decay[j],w=weight*base[j];
            weight*=ratio;
            State &p=past[j];
            for(int i=0;i<8;i++){
                p[i]=a*p[i]+inc[i];
                res[i]+=w*p[i];
            }
        }
        const double D=tgamma(2.-q)*pow(h,q),den=1.+D,d=D/den;
        for(int i=0;i<2;i++){
            const double wi=i==0 ? 2.*x[3] : .5*x[2];
            const double rate=lambda*wi/((1.+.2*wi)*(1.+.3*x[6+i]));
            const double a=D*(-rate*x[i]+x[4+i])-res[i];
            const double u=D*(rate*x[i]-x[2+i])-res[2+i];
            const double e=D*(x[2+i]-x[4+i])-res[4+i];
            inc[i]=(a+d*(e+d*u))/(1.+D*rate*(1.-d*d));
            inc[2+i]=(u+D*rate*inc[i])/den;
            inc[4+i]=(e+D*inc[2+i])/den;
            inc[6+i]=(D*(.6*x[2+i]+.4*wi-x[6+i])-res[6+i])/den;
        }
        for(int i=0;i<8;i++){
            x[i]+=inc[i];
            if(!(x[i]>=0. && x[i]<=1.4))return 4;
        }
        for(int i=0;i<2;i++){
            mass=max(mass,abs(x[i]+x[2+i]+x[4+i]-1.));
            maxb=max(maxb,x[6+i]);
        }
        if(path)copy(x.begin(),x.end(),path+n*8);
        const double mean=.5*(x[6]+x[7]);
        if(n==1){out[0]=mean;out[1]=.4*x[2]+.7*x[3];}
        if(n==2)out[2]=mean;
        if(n==k)out[3]=mean;
        if(n==N)out[4]=mean;
    }
    out[5]=mass;out[6]=minq;out[7]=maxq;out[8]=maxb;
    return mass<1.e-10 ? 0 : 5;
}
