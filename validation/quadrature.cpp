// Independent sum-of-exponentials evaluation of increment history.
// Build with a C++17 compiler. The Python driver supplies the Gauss nodes.
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
using namespace std;
using Triples = array<double,6>;
extern "C" int runstore(int M,int k,int count,int panels,const double *absc,const double *w,double *observed,double *all){
    int N=count*panels;
    double h=1./M/M, lam=1.-1./M;
    // ln s is integrated on [-75,5] using equal-width panels.
    double dh=80./panels;
    vector<double> decay(N),base(N),start(count);
    vector<Triples> history(N,Triples{});
    for(int i=0;i<count;i++){
        start[i]=-75.+.5*dh*(1.+absc[i]);
        for(int l=0;l<panels;l++){
            int r=panels*i+l;
            double s=exp(start[i]+dh*l);
            decay[r]=exp(-s);
            base[r]=.5*dh*w[i]*(-expm1(-s))/s;
        }
    }
    Triples sol{.4,.1,0.,0.,0.,0.},diff{};
    for(int n=1;n<=M;n++){
        double b=(sol[4]+sol[5])/2;
        double r=n==1 ? 2. : max(2.,-log(b));
        double q=n==1 ? .5 : .5+(-.10+(.16+.04*sin(r)/r)/r)/r;
        if(!(q>.4 && q<.6))return 1;
        Triples rhs{};
        double C=(1.-q)/tgamma(q), ratio=exp(q*dh);
        for(int i=0;i<count;i++){
            double f=C*exp(start[i]*q);
            for(int l=0;l<panels;l++,f*=ratio){
                int pos=panels*i+l;
                double a=decay[pos], weight=f*base[pos];
                Triples &z=history[pos];
                for(int v=0;v<6;v++){
                    z[v]=a*(z[v]+diff[v]);
                    rhs[v]+=weight*z[v];
                }
            }
        }
        double D=tgamma(2.-q)*pow(h,q);
        for(int i=0;i<2;i++){
            double I=sol[i],R=sol[i+2],B=sol[i+4],S=1.-I-R;
            double WI=(i==0 ? 2. : .5)*sol[1-i];
            double force=lam*WI/((1.+.2*WI)*(1.+.3*B));
            double v=D*(force*S-I)-rhs[i], u=D*(I-R)-rhs[i+2];
            diff[i]=(v-D*force*u/(1.+D))/(1.+D*(1.+force)+D*D*force/(1.+D));
            diff[i+2]=(u+D*diff[i])/(1.+D);
            diff[i+4]=(D*(.6*I+.4*WI-B)-rhs[i+4])/(1.+D);
        }
        for(int v=0;v<6;v++)sol[v]+=diff[v];
        double mean=(sol[4]+sol[5])/2;
        if(all)for(int v=0;v<6;v++)all[(n-1)*6+v]=sol[v];
        if(n==1)observed[0]=mean;
        if(n==2)observed[1]=mean;
        if(n==k)observed[2]=mean;
        if(n==M)observed[3]=mean;
    }
    return 0;
}

extern "C" int runpath(int M,int k,int count,int panels,const double *absc,const double *w,double *observed){
    return runstore(M,k,count,panels,absc,w,observed,nullptr);
}
