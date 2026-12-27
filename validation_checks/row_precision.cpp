// Precision audit for the two long records in Appendix H.4.
// C++17. Compile without fast-math. This independent mean recurrence uses
// all increments, with the forcing at its initial value on these two grids.
// The separate full network test in independent_rows.py checks the reduction.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <limits>
#include <cassert>
#include <array>
#include <map>
#include <algorithm>
using R=long double;
static_assert(std::numeric_limits<R>::digits>=64,"Use extended precision.");
const R half=0.5L, J=.23L;
R psi(R r){return -.1L+.16L/r+.04L*sinl(r)/(r*r);}
struct Experiment{
 int m,M; R L,x;
 std::vector<R> root,loglag;
 Experiment(int b,int n):m(b),M(n),L(b*logl(2)),x(ldexpl(1,-b/2)),root(n+1),loglag(n+1){
    for(int j=1;j<=M;++j){root[j]=sqrtl(j);loglag[j]=logl(j);}
 }
 // For |z|<0.06 the absolute remainder after degree 11 is < 5e-24.
 static R power_correction(R z){
    R v=1.L;
    for(int k=11;k>=1;--k) v=1.L+v*(z/k);
    return v;
 }
 std::vector<R> path(int end, R a, bool truth=false) const {
   std::vector<R> dy(end+1), y(end+1);
   for(int t=1;t<=end;t++){
     R u=0;
     if(t>1){
       R r=L/2-logl(y[t-1]);assert(r>2);
       u=(truth?psi(r):a)/r;
     }
     assert(fabsl(u)*loglag[t]<.06L);
     R d=tgammal(1.5L-u)*expl(-u*L);
     R history=0, c=0, prev=1;
     for(int l=1;l<t;l++){
       R w=root[l+1]*power_correction(-u*loglag[l+1]);
       R v=(w-prev)*dy[t-l]-c, next=history+v;
       c=(next-history)-v; history=next; prev=w;
     }
     dy[t]=(d*(J-x*y[t-1])-history)/(1+x*d);
     y[t]=y[t-1]+dy[t];
     assert(y[t]>0);
   }
   return y;
 }
 void check() const{
   auto y=path(M,0,true);
   R eps=32*powl(M,.375L)/(L*L);
   std::vector<int> rows;
   for(int k=2;k<=int(logl(L));k++){
     int j=int(powl(M,1.L-1.L/k));
     while(powl(j,k)>powl(M,k-1)) --j;
     while(powl(j+1,k)<=powl(M,k-1)) ++j;
     rows.push_back(j);
   }
   rows.push_back(M);
   for(int j:rows) {
     std::map<R,R> cache;
     for(int sign:{-1,1}){
       R target=y[j]+sign*eps;
       auto residual=[&](R a){
         if(!cache.count(a))cache.emplace(a,path(j,a)[j]);
         return cache.at(a)-target;
       };
       R a=-.6L,b=.4L,fa=residual(a),fb=residual(b);
       assert(fa>0 && fb<0);
       bool done=false;
       for(int step=1;step<=16;step++){
         assert(fb!=fa);
         R t=b-fb*(b-a)/(fb-fa), ft=residual(t);
         printf("%d,%d,%d,%d,%d,%.21Lg,%.21Lg,%.21Lg,%.21Lg,%.21Lg\n",
           m,M,j,sign,step,t,t-b,ft,y[j],target);
         fflush(stdout);
         R delta=fabsl(t-b);
         a=b;fa=fb;b=t;fb=ft;
         if((delta<1e-13L && fabsl(ft)<1e-14L) || ft==0){done=true;break;}
       }
       assert(done && fabsl(fb)<1e-14L);
       // Confirm signs at both ends of the finest dyadic cell. It is
       // nested in the cells used by the coarser stopping rules.
       R width=ldexpl(1,-36), lo=floorl(b/width)*width;
       assert(residual(lo)>0 && residual(lo+width)<0);
     }
   }
 }
};
int main(){
 puts("m,M,row,sign,iteration,a,step,residual,y,target");
 Experiment(640,1024).check();Experiment(704,8192).check();
}

