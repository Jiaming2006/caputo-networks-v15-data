// Caputo collocation in Y,D coordinates. Unknowns per panel are the increments
// at right Radau nodes. No coefficient from the long/short asymptotic laws is used.
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <cstdio>
#include <limits>
using namespace std;
#ifndef DEG
#define DEG 6
#endif
constexpr int d=DEG, ny=6, n=d*ny, nm=36;
using V=array<double,ny>;
using M=array<V,nm>;
struct Panel {double a,b; V y; V f[d]; M moments;};
struct Jet{
 double x; V g;
 Jet(double v=0):x(v),g{}{}
};
Jet operator+(const Jet&a,const Jet&b){ Jet c(a.x+b.x); for(int i=0;i<ny;i++) c.g[i]=a.g[i]+b.g[i]; return c;}
Jet operator-(const Jet&a,const Jet&b){ Jet c(a.x-b.x); for(int i=0;i<ny;i++) c.g[i]=a.g[i]-b.g[i]; return c;}
Jet operator*(const Jet&a,const Jet&b){ Jet c(a.x*b.x); for(int i=0;i<ny;i++) c.g[i]=a.g[i]*b.x+b.g[i]*a.x; return c;}
Jet operator/(const Jet&a,const Jet&b){ Jet c(a.x/b.x); for(int i=0;i<ny;i++) c.g[i]=(a.g[i]-b.g[i]*c.x)/b.x; return c;}
double psi_gamma(double x){ double r=0; while(x<10){r-=1/x; x++;}double z=1/(x*x);return r+log(x)-.5/x-z*(1./12-z*(1./120-z*(1./252-z*(1./240-z/132))));}
struct Solver{
 char law;
 double scale,logtime,loss,th[d],mom[nm][d],edge[nm][d],bin[nm][nm];
 long double L[d][d];
 bool startup;
 V initial;
 M old{};double last=0;
 vector<Panel> history;
 Solver(char law_, double lnt, double loss_, bool sh, const double *theta):
 law(law_),scale(exp(lnt*(law=='D'?.7:.5))),logtime(lnt),loss(loss_),startup(sh){
 initial=sh? V{}:V{.3,.1,0,0,0,0}; if(law=='S'&&!sh)initial={1,0,0,0,0,0};
 for(int i=0;i<d;i++)th[i]=theta[i];
 for(int k=0;k<nm;k++){bin[k][0]=bin[k][k]=1; for(int j=1;j<k;j++)bin[k][j]=bin[k-1][j-1]+bin[k-1][j];}
 // Lagrange polynomials through 0 and positive nodes, coefficients of u^(j+1)
 for(int i=0;i<d;i++){
 long double a[d]={};a[0]=1.L/th[i];int degree=0;
 for(int m=0;m<d;m++)if(m!=i){
   degree++;
   for(int j=degree;j>=0;j--)a[j]=((j?a[j-1]:0)-th[m]*a[j])/((long double)th[i]-th[m]);
 }
 for(int j=0;j<d;j++)L[j][i]=a[j];
 for(int k=0;k<nm;k++){
    long double e=0,h=0;
    for(int j=0;j<d;j++){
       e+=(j+1)*a[j]/(1+j+k);
       long double p=0;
       for(int r=0;r<=j;r++)if(((k+r)&1)==0)p+=bin[j][r]/(1+k+r);
       h+=(j+1)*a[j]*ldexpl(p,-j);
    }
    edge[k][i]=e;mom[k][i]=h;
 }
 }
 }
 void fun(V state,Jet *f,double &q,V &dq){
    Jet x[6];
    for(int j=0;j<ny;j++){ x[j].x=scale*state[j];x[j].g[j]=scale; }
    bool single=law=='S';
    if(startup){x[0].x+=single?1:.3; x[1].x+=single?0:.1;}
    auto &y=x[0],&u=x[1],&r=x[2],&s=x[3],&b=x[4],&v=x[5];
    auto N=[](Jet i,Jet wi,Jet r,Jet b){
       Jet t=.2*wi+.3*b+.06*wi*b;
       return wi*(i+r+t)/(1+t);
    };
    Jet n1=N(y+u,y-u,r+s,b+v),n2=N(.5*(y-u),.5*(y+u),.5*(r-s),.5*(b-v));
    f[0]=single?0-y*(y+r):0-loss*y-(1-loss)*(.5*n1+n2);
    f[1]=0-(2-loss)*u-(1-loss)*(.5*n1-n2);
    if(single)f[1]=0-u;
    f[2]=y-r; f[3]=u-s; f[4]=y-b; f[5]=.2*u-v;
    double bb=single?state[4]:.75*state[4]+.25*state[5];
    q=law=='D'?.7:.5;dq={};
    if(bb>0){
      double t=(single?0:log(2.))-log(bb)-logtime*(law=='D'?.7:.5);
      double co=law=='A'?-.09:law=='C'?-.065+.05*sin(2*log(t)):-.5*log(M_PI/4);
      double cd=law=='C'?.1*cos(2*log(t)):0;
      double dqb;
      if(law=='D'){
          double den=1+2*bb*scale;
          q+=.4*bb*scale/den; dqb=.4*scale/(den*den);
      }else if(single&&t<=3){q+=co/3;dqb=0;}
      else{q+=co/t;dqb=(co-cd)/(t*t*bb);}
      dq[4]=single?dqb:.75*dqb; dq[5]=single?0:.25*dqb;
    }
 }
 void add_old(const Panel& p){
    // old[k] = integral (s / p.b)^k dU(s) on [0, p.b].
    double ar=p.a/p.b,br=1-ar,ap[nm],bp[nm];ap[0]=bp[0]=1;
    for(int k=1;k<nm;k++){ap[k]=ap[k-1]*ar;bp[k]=bp[k-1]*br;}
    V E[nm]{};
    for(int k=0;k<nm;k++){
       for(int i=0;i<d;i++)for(int j=0;j<ny;j++)E[k][j]+=edge[k][i]*p.f[i][j];
       if(!k)E[k]=p.f[d-1];
       for(int j=0;j<ny;j++)old[k][j]*=ap[k];
       for(int l=0;l<=k;l++){
          double z=bin[k][l]*ap[k-l]*bp[l];
          for(int j=0;j<ny;j++)old[k][j]+=z*E[l][j];
       }
    }
    last=p.b;
 }
 void sumseries(double a,double r,double q,const M &m,V&h,V&dh){
   double loga=log(a),w=exp(q*loga),dw=loga*w;
   for(int l=0;l<nm;l++){
     for(int j=0;j<ny;j++){h[j]+=w*m[l][j];dh[j]+=dw*m[l][j];}
     double rn=r/(l+1);
     dw=rn*(w+(q+l)*dw); w*=rn*(q+l);
     if(l>=3 && w<2e-19) break;
   }
 }
 void weights(double x,double q,bool prev,double *v,double *dv){
     // exact moments for the current and immediately preceding panels
     long double p=1-(long double)q,t=x,l=logl(t),r=prev?logl(t-1):0;
     long double a=expl(l*p),b=prev?expl(r*p):0;
     long double y=(a-b)/p,dy=(-l*a+r*b+y)/p,W[d],D[d];
     for(int j=0;j<d;j++){
        if(j){y=(j*t*y-b)/(j+p);dy=(j*t*dy+r*b+y)/(j+p);}
        W[j]=(j+1)*y;D[j]=(j+1)*dy;
     }
     for(int i=0;i<d;i++){
        long double z=0,dz=0;
        for(int j=0;j<d;j++){z+=W[j]*L[j][i];dz+=D[j]*L[j][i];}
        v[i]=z;dv[i]=dz;
     }
 }
 void integrals(int j,double t,double width,double q,V&h,V&dh){
   if(last>0)sumseries(width/t,last/t,q,old,h,dh);
   for(int l=0;l<(int)history.size();l++){
      const auto &p=history[l];
      if(l+1==(int)history.size()){
        double w[d],wd[d],ratio=width/(p.b-p.a),m=log(ratio),rr=exp(q*m);
        weights((t-p.a)/(p.b-p.a),q,true,w,wd);
        for(int i=0;i<d;i++)for(int k=0;k<ny;k++){
          h[k]+=rr*w[i]*p.f[i][k];dh[k]+=rr*(wd[i]+m*w[i])*p.f[i][k];
        }
      } else {
        double distance=t-.5*(p.a+p.b);
        sumseries(width/distance,.5*(p.b-p.a)/distance,q,p.moments,h,dh);
      }
   }
 }
 int advance(double a,double b,V &y,double *out){
    while(!history.empty()&&history.front().b<=.21*a){add_old(history.front());history.erase(history.begin());}
    Panel p{};p.a=a;p.b=b;p.y=y;
    double w=b-a,logw=log(w);
    for(int it=0;it<20;it++){
      double mat[n][n+1]={};
      for(int i=0;i<d;i++){
        V u=y;for(int j=0;j<ny;j++)u[j]+=p.f[i][j];
        Jet f[ny]; V dq;double q;
        fun(u,f,q,dq);
        if(!(q>0&&q<1))return -3;
        V h{},dh{};
        integrals(i,a+w*th[i],w,q,h,dh);
        double z[d],dz[d];weights(th[i],q,false,z,dz);
        double inv=exp(lgamma(1-q)+q*logw+(q-(law=='D'?.7:.5))*logtime);
        double l=logw+logtime-psi_gamma(1-q);
        for(int j=0;j<ny;j++){
           int row=ny*i+j;
           for(int k=0;k<d;k++){h[j]+=z[k]*p.f[k][j];dh[j]+=dz[k]*p.f[k][j];mat[row][ny*k+j]=z[k];}
           mat[row][n]=inv*f[j].x-h[j];
           for(int k=0;k<ny;k++)
              mat[row][ny*i+k]+=(dh[j]-inv*l*f[j].x)*dq[k]-inv*f[j].g[k];
        }
      }
      for(int k=0;k<n;k++){
         int im=k;
         for(int l=k+1;l<n;l++)if(abs(mat[l][k])>abs(mat[im][k]))im=l;
         if(im!=k)for(int j=k;j<=n;j++)swap(mat[im][j],mat[k][j]);
         for(int i=k+1;i<n;i++){
            double fac=mat[i][k]/mat[k][k];
            for(int j=k+1;j<=n;j++)mat[i][j]-=fac*mat[k][j];
         }
      }
      double mx=0,sz=0;
      for(int i=n-1;i>=0;i--){
          for(int j=i+1;j<n;j++)mat[i][n]-=mat[i][j]*mat[j][n];
          mat[i][n]/=mat[i][i];
          if(!isfinite(mat[i][n]))return -2;
          p.f[i/ny][i%ny]+=mat[i][n];
          mx=max(mx,abs(mat[i][n]));
          sz=max(sz,abs(p.f[i/ny][i%ny])+abs(y[i%ny]));
      }
      if(it>0 && mx<7.e-14*sz) {
         for(int k=0;k<nm;k++)for(int j=0;j<ny;j++){
            for(int i=0;i<d;i++)p.moments[k][j]+=mom[k][i]*p.f[i][j];
            if(!k)p.moments[k][j]=p.f[d-1][j];
         }
         history.push_back(p);
         for(int j=0;j<ny;j++){out[j]=y[j];y[j]+=p.f[d-1][j];}
         for(int i=0;i<d;i++)for(int j=0;j<ny;j++)out[ny*(i+1)+j]=p.f[i][j];
         return it+1;
      }
    }
    return -1;
 }
};
extern "C" int solve(int law,double logtime,double loss,int sh,const double *theta,const double *mesh,int panels,double *out){
 Solver sol((char)law,logtime,loss,sh,theta);V y=sol.initial;
 int imax=0;
 for(int i=0;i<panels;i++){
    int k=sol.advance(mesh[i],mesh[i+1],y,out+i*ny*(d+1));
    if(k<0){fprintf(stderr,"unexpected Newton result %d on panel %d of %d (%g)\n",k,i,panels,mesh[i+1]);return k;}
    imax=max(k,imax);
 }
 return imax;
}
// Dense output in transformed coordinates; coefficient order is low to high.
extern "C" void sample(const double *mesh,const double *coef,int start,int count,int panel,double *out){
 for(int n=0;n<count;n++){
    double t=start+n;
    while(mesh[panel+1]<t)panel++;
    const double* c=coef+panel*(d+1)*ny;
    double u=(t-mesh[panel])/(mesh[panel+1]-mesh[panel]),val[ny];
    for(int j=0;j<ny;j++){
       double y=c[d*ny+j];for(int k=d-1;k>=0;k--)y=y*u+c[k*ny+j];val[j]=y;
    }
    for(int j=0;j<ny;j+=2){out[ny*n+j]=val[j]+val[j+1];out[ny*n+j+1]=.5*(val[j]-val[j+1]);}
 }
}
