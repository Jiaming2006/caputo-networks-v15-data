// Direct all-lag check of Proposition C.2, printing N and v_N/beta.
// Use a C++17 compiler with at least 64 significand bits in long double.
// No saved trajectory, Laplace approximation or analytic error profile is used.
// Example: g++ -std=c++17 -O3 c2independent.cpp -o fixed_direct && ./fixed_direct
#include <limits>
#include <cmath>
#include <cstdio>
#include <cassert>
#include <vector>
using R=long double;
static_assert(std::numeric_limits<R>::digits>=64,"extended precision required");
int main(){
 const R a=.5L, m=.5L, j=.25L, beta=m*j/tgammal(1+a), t=1e-5L;
 for(int n : {32,128,256,512,2048,8192,16384}){
    std::vector<R> y(n+1,0);
    const R step=t/n;
    for(int row=1;row<=n;row++){
       R q=a;
       if(row>1){
          // Invert b(t)=beta t^a at the last computed state to query the order.
          R r=logl(beta/y[row-1])/a, lo=0,hi=.125L;
          const R rhs=-logl(m)+log1pl(-y[row-1]/j);
          assert(y[row-1]<beta*powl(4e-4L,a) && rhs>0);
          for(int k=0;k<70;k++){
             R x=(lo+hi)/2;
             if(x*r-lgammal(1-x)>rhs)hi=x;else lo=x;
          }
          q+=(lo+hi)/2;
       }
       R D=tgammal(2-q)*powl(step,q),temp=0,compens=0,prev=1;
       // Sum the historical increments using the current order throughout.
       for(int l=1;l<row;l++){
          R nxt=powl(l+1,1-q);
          R diff=(nxt-prev)*(y[row-l]-y[row-l-1])-compens;
          R acc=temp+diff;
          compens=(acc-temp)-diff;
          temp=acc;prev=nxt;
       }
       // The local term is implicit, D_h^q y(row)= j - y(row).
       y[row]=(y[row-1]+D*j-temp)/(1+D);
    }
    printf("%5i %.16Lf\n",n,(y[n]-beta*powl(t,a))/(step*powl(t,a-1)*beta));fflush(stdout);
 }
}
