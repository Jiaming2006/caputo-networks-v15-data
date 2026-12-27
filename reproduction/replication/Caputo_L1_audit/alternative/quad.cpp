// Independent continuous-equation solver. No main L1 or asymptotic data enter the history sums.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
using Vec=array<double,6>;  // I, R, B
struct Run{
    char law; int k, z, m;
#if defined(WIDESCALE)
    long double scale;
#else
    double scale;
#endif
    double alpha,h,logh;
#ifdef LONGNEWTON
    long double lambda;
#else
    double lambda;
#endif
    double initial[2],W[2][2],G[2][2],a,kappa;
    bool mono;
#ifdef STARTUP
    static constexpr bool startup=true;
#else
    static constexpr bool startup=false;
#endif
    vector<double> grid;
    vector<Vec> changes,derlinear;
#ifdef QUARTIC
    // Degree-four one-sided product interpolation. pl[j][l] is coeff. of P_l(2u-1)
    // in dY/du; D[j][l][i] expresses it in the increments of the last four steps.
    vector<array<Vec,4>> pl;
    using Mat=array<array<double,4>,4>;
    vector<Mat> D;
    void grid4(){
        grid.push_back(0.);
        constexpr int first=-33;
        grid.push_back(ldexp(h,first));
        for(int p=first;p<(mono||startup?3:3*k);p++)
            for(int i=1;i<=m;i++) {
                double u=double(i)/m;
                double t=exp(log(2.)*u+(log(1.5)-.5*log(2.))*pow(sin(M_PI*u),2));
                if((mono||startup) && p==2)t=1+u; // align all integers 1..8
                if(i==m)t=2;
                if(2*i==m)t=1.5;
                grid.push_back(ldexp(h,p)*t);
            }
        pl.resize(grid.size());D.resize(grid.size());
        for(int j=1;j<(int)grid.size();j++){
            D[j][0][0]=1;
            if(j<5)continue; // first four tiny panels use linear interpolation
            double L[3][7],dt=grid[j]-grid[j-1];
            for(int r=0;r<3;r++){
                double v=(grid[j]-grid[j-2-r])/dt;
                L[r][0]=v*(1-v);
                L[r][1]=L[r][0]*(1-2*v);L[r][2]=L[r][0]*(1-5*v+5*v*v);
                for(int i=0;i<4;i++)L[r][3+i]=(i<=r+1)-(i==0?v:0);
            }
            for(int r=0;r<3;r++){
                double div=L[r][r];
                for(int i=r;i<7;i++)L[r][i]/=div;
                for(int s=0;s<3;s++)if(s!=r){
                    double f=L[s][r];
                    for(int i=r;i<7;i++) L[s][i]-=f*L[r][i];
                }
            }
            for(int r=1;r<4;r++) for(int i=0;i<4;i++)D[j][r][i]=L[r-1][3+i];
        }
    }
    double integral4(int n,double q,Vec &hist) const{
        double t=grid[n],dt=t-grid[n-1];
        for(int j=1;j<n;j++){
            double half=.5*(grid[j]-grid[j-1]),mid=t-grid[j-1]-half,r=half/mid;
            if(j==1 && r>.45) { // a long first, linear panel requires exact moments
                double b0=(pow(t,1-q)-pow(t-grid[1],1-q))/((1-q)*grid[1]);
                for(int i=0;i<6;i++)hist[i]+=b0*changes[1][i];
                continue;
            }
            double w=exp(-q*log(mid)),b0=1,b1=r*q/3,b2=0,b3=0;
            double cc=q*r;
            for(int m=2;cc>2e-17 && m<=50;m++){
                cc*=r*(q+m-1)/m;
                if(m%2==0){
                    b0+=cc/(m+1);
                    b2+=cc*m/((m+1)*(m+3));
                }else {
                    b1+=cc/(m+2);
                    b3+=cc*(m-1)/((m+2)*(m+4));
                }
            }
            const auto& a4=pl[j];
            for(int i=0;i<6;i++)hist[i]+=w*(b0*a4[0][i]+b1*a4[1][i]+b2*a4[2][i]+b3*a4[3][i]);
        }
        double coef=exp(-q*log(dt))/(1-q),mass=0;
        for(int l=0;l<4;l++){
            mass+=coef*D[n][l][0];
            for(int r=1;r<min(4,n);r++)for(int i=0;i<6;i++)
                hist[i]+=coef*D[n][l][r]*changes[n-r][i];
            coef*=(l+q)/(l+2-q);
        }
        return mass;
    }
#endif
    Run(char ch,int kk,int zz,int mm) : law(ch),k(kk),z(zz),m(mm) {
        mono=law=='U'; alpha=law=='D'?.7:.5;
        logh=mono?-k*log(10.):0; h=mono?1.:ldexp(1.,-k); scale=mono?exp(logh*.5L):1;
        if(startup){h=1.;logh=-k*log(2.); scale=exp2(-k*alpha);}
        if(scale==0){fprintf(stderr,"need extended exponent range\n"); abort();}
        lambda=mono?1:decltype(lambda)(1)-z*exp2(-k*alpha);
        for(int i=0;i<2;i++){
            initial[i]=mono?1:startup?(i==0?.4:.1):0;
            for(int j=0;j<2;j++){
                W[i][j]=i==j?0:mono?1:i==0?2:.5;
                G[i][j]=mono?(i==j):i==j?.6:.4*W[i][j];
            }
        }
        a=mono?0:.2; kappa=mono?0:.3;
#ifdef QUARTIC
        grid4();
#else
        // First panel graded by the power 6, then m equal intervals per dyadic panel.
        grid.push_back(0.);
        const int first=-26;
        for (int i=1;i<=m;i++) grid.push_back(ldexp(h,first)*pow(double(i)/m,6.));
        for (int p=first;p<(mono||startup?3:3*k);p++)
            for(int i=1;i<=m;i++) grid.push_back(ldexp(h,p)*(1.+double(i)/m));
#endif
        changes.resize(grid.size()); derlinear.resize(grid.size());
    }
    double order(double bb) const {
        if(bb<=0) return alpha;
        if(law=='U')return .5-.5*log(M_PI/4)/max(3.,-log(bb)-.5*logh);
        if(law=='D')return .7+.4*bb/(1+2*bb);
        double r=log(2/bb)-logh*alpha;
        if(law=='A')return .5-.09/r;
        if(law=='B')return .5-.5*log(M_PI/4)/r;
        return .5+(-.065+.05*sin(2*log(r)))/r;
    }
    // Integral on panel [t_{j-1},t_j] with u in [0,1].  The derivative times
    // panel width is change + (2u-1)*derlinear. Kernel = dist^-q (1-r*u)^-q.
    static inline void moments(double q,double r,double &b0,double &b1){
        if(r<.0001) {
            double c=q*r, e=.5*(q+1)*r*c, f=(q+2)*r*e/3;
            b0=1+c/2+e/3+f/4;
            b1=c/6+e/6+3*f/20;
        }else if (r<.05) {
            double c=1; b0=1; b1=0;
            for (int i=1;i<=12;i++){
                c*=r*(q+i-1)/i;
                b0+=c/(i+1);
                b1+=c*i/((i+1)*(i+2));
            }
        }else {
            double p=exp((1-q)*log1p(-r));
            b0=(1-p)/(r*(1-q));
            b1=2/r*(b0-(1-(1-r)*p)/(r*(2-q)))-b0;
        }
    }
    Vec solve(int n,const Vec &old,double q) const {
        const double t=grid[n],dt=t-grid[n-1], s=(n==1?0:dt/(dt+grid[n-1]-grid[n-2]));
        Vec hist{};
#ifdef QUARTIC
        double mass=integral4(n,q,hist);
#else
        for(int j=1;j<n;j++){
            double dist=t-grid[j-1],r=(grid[j]-grid[j-1])/dist;
            double b0,b1; moments(q,r,b0,b1);
            double w=exp(-q*log(dist)); b0*=w;b1*=w;
            for (int i=0;i<6;i++) hist[i]+=b0*changes[j][i]+b1*derlinear[j][i];
        }
        const double g=exp(-q*log(dt))/(1-q),b1=g*q/(2-q),mass=g+s*b1;
#endif
        Vec bar;
#ifdef LONGNEWTON
        array<long double,6> y{};
#else
        Vec y;
#endif
        for(int i=0;i<6;i++) {
#ifndef QUARTIC
            if(n>1)hist[i]-=s*b1*(dt/(grid[n-1]-grid[n-2]))*changes[n-1][i];
#endif
            bar[i]=old[i]-hist[i]/mass;
        }
        const double d=tgamma(1-q)*exp((q-alpha)*logh)/mass;
#ifdef LONGNEWTON
        long double b=1.L+(long double)d*scale;
#else
        double b=1+d*scale;
#endif
        for(int i=0;i<6;i++)y[i]=old[i];
        for(int it=0;it<32;it++) {
            long double I[2],F[2],J[2][2]; for(int i=0;i<2;i++)I[i]=initial[i]+scale*y[i];
            for(int i=0;i<2;i++){
                int j=1-i;
                y[i+2]=(bar[i+2]+d*I[i])/b;
                y[i+4]=(bar[i+4]+d*(G[i][i]*I[i]+G[i][j]*I[j]))/b;
                long double L=W[i][j]*I[j],aa=1+a*L,kk=1+kappa*scale*y[i+4];
                long double inc=lambda*L/(aa*kk),S=1-I[i]-scale*y[i+2];
                F[i]=y[i]-bar[i]-d*(S*inc-I[i]);
                for(int l=0;l<2;l++) {
                    long double dS= i==l?-scale*(1+d*scale/b):0;
                    long double dinc=lambda*W[i][l]*scale/(aa*aa*kk)-kappa*inc/kk*scale*scale*d/b*G[i][l];
                    J[i][l]=(i==l?b:0)-d*(S*dinc+inc*dS);
                }
            }
            double det=J[0][0]*J[1][1]-J[0][1]*J[1][0];
            double e0=(F[0]*J[1][1]-F[1]*J[0][1])/det,e1=(F[1]*J[0][0]-F[0]*J[1][0])/det;
            if(it>0&&max(abs(e0),abs(e1))<=(t<100?1e-15:3e-12)*max(1e-12,double(max(abs(y[0]),abs(y[1]))))) {
                Vec out;for(int i=0;i<6;i++)out[i]=y[i];return out;
            }
            y[0]-=e0; y[1]-=e1;
        }
        fprintf(stderr,"Newton failed %c %d %d %d\n",law,k,m,n);abort();
    }
    void run(){
        Vec y{}; if(!mono&&!startup){y[0]=.4;y[1]=.1;}
        double q=alpha;
        for (int n=1;n<(int)grid.size();n++){
            Vec x{};
            double last=0,lastF=0;
            for(int it=0;;it++){
                x=solve(n,y,q);
                double b=(x[4]+x[5])*.5,F=order(b)-q;
                if (abs(F)<3e-15 && b>0) break;
                if(it>=16){ fprintf(stderr,"Order failed %c %d %d %d q=%.16g F=%.16g\n",law,k,m,n,q,F);abort();}
                double q2=q+F;
                if(it!=0&&abs(F-lastF)>2e-15) q2=q-F*(q-last)/(F-lastF);
                last=q;lastF=F; q=q2;
            }
            const double t=grid[n],dt=t-grid[n-1];
            for (int i=0;i<6;i++){
                changes[n][i]=x[i]-y[i];
                if(n>1) {
                    double ds=grid[n-1]-grid[n-2];
                    derlinear[n][i]=dt/(dt+ds)*(changes[n][i]-dt/ds*changes[n-1][i]);
                }
            }
#ifdef QUARTIC
            for(int l=0;l<4;l++)for(int r=0;r<min(n,4);r++)for(int i=0;i<6;i++)
                pl[n][l][i]+=D[n][l][r]*changes[n-r][i];
#endif
            y=x;
            for(int i=0;i<2;i++){
                double I=initial[i]+scale*x[i],R=scale*x[2+i],B=scale*x[4+i];
                if(!(I>=0 && R>=0 && B>=0 && I+R<=1+1e-13 && B<=1.4))abort();
            }
            if(startup){
                if(t==floor(t)&&t<=8) {
                    printf("%c,%d,%d,%d,%d,%.17g,%.17g,%.17g",law,k,z,m,int(t),q,-x[0]-x[2],-x[1]-x[3]);
                    for(double val:x)printf(",%.17g",val);
                    printf("\n");
                }
            } else if(mono) {
                if(t==floor(t)&&t<=8) {
                    printf("U,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n",k,m,int(t),q,-x[0]-x[2],x[0],x[2],x[4]);
                }
            } else if ((t/h<=4 && t/h==floor(t/h))||t==1||n==(int)grid.size()-1) {
                printf("%c,%d,%d,%d,%.0f,%.17g,%.17g,%.17g,%.17g",law,k,z,m,t/h,t,q,1-y[0]-y[2],1-y[1]-y[3]);
                for(double val:y)printf(",%.17g",val);
                printf(",%.17g\n",pow(t,alpha*.5)*(.5*y[0]+y[1]));
            }
        }
        fflush(stdout);
    }
};
int main(int argc,char**argv){
    if(argc<4)return 1;
    if(Run::startup)printf("law,k,z,level,j,q,dS1,dS2,dI1,dI2,dR1,dR2,dB1,dB2\n");
    else if(argv[1][0]=='U')printf("law,k,level,j,q,dS,dI,dR,dB\n");
    else printf("law,k,z,level,j,t,q,S1,S2,I1,I2,R1,R2,B1,B2,Z\n");
    for(int a=3;a<argc;a++){
        int m=atoi(argv[a]);
        for(char *c=argv[1];*c;c++){
            if(Run::startup) {
                for(int k:{48,56,96,104,192,200})
                    for(int z=-1;z<=1;z++)Run(*c,k,z,m).run();
                if(*c=='B')for(int k=58;k<=72;k+=2)
                    for(int z=-1;z<=1;z++)Run(*c,k,z,m).run();
            }
            else if(*c=='U')for(int k:{4,5,6,7,8,32,128,512,2048})Run('U',k,0,m).run();
            else for(int z=-1;z<=1;z++)Run(*c,atoi(argv[2]),z,m).run();
        }
    }
}
