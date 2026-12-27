// Diagnostic for the example in Proposition prop:endpoint.
// Use the C++17 long double type with at least a 64-bit significand.
// The Laplace trapezoidal formula for the increment kernel is
// a_j(q) = (1-q)/Gamma(q) int exp(q y - j exp y)
//                 * (1-exp(-exp y))/exp y dy,  j >= 1.
// The rate exp(y) does not depend on the current order, so every
// previous increment is reweighted at the order selected for this row.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using real = long double;
static_assert(std::numeric_limits<real>::digits >= 64,
              "Extended precision is needed to repeat the long runs.");
constexpr real alpha=0.5L, j=0.25L, m=0.5L, T=1.e-5L;
const real ell=-std::log(m), beta=m*j/std::tgamma(1+alpha);
const real gamma_E=0.577215664901532860606512090082402431L;
constexpr real zeta2=1.64493406684822643647L, zeta3=1.20205690315959428540L;

real order(real b) {
    if (b==0) return alpha;
    const real r=std::log(beta/b)/alpha;
    if (!(r>10)) throw std::runtime_error("Outside the defining branch");
    const real rhs=ell+std::log1p(-b/j);
    real x=rhs/(r-gamma_E);
    for(int k=0; k<10; ++k) {
        const real residual=r*x-std::lgamma(1-x)-rhs;
        if (std::abs(residual)<4.e-18L && 0<x && x<0.125L)
            return alpha+x;
        // Newton with a truncated slope. Check the untruncated equation.
        x-=residual/(r-gamma_E-x*(zeta2+x*zeta3));
    }
    throw std::runtime_error("Order inversion failed");
}

real solve(int N, int panels) {
    // Spacing 1/panels, y on [-100,4]. The first and last nodes have
    // full weight, as in the truncation of the infinite trapezoidal sum.
    const int length=104*panels+1;
    std::vector<real> coeff(length), loss(length), state(length,0);
    for(int k=0;k<length;++k) {
        real rate=std::exp((real)k/panels-100);
        loss[k]=-std::expm1(-rate);
        coeff[k]=loss[k]/rate;
    }
    const real h=T/N, unit=beta*std::sqrt(h);
    real B=0, inc=0;
    for(int n=1;n<=N;++n) {
        real q=order(B*unit), ratio=std::exp(q/panels);
        real D=std::tgamma(2-q)*std::pow(h,q);
        real total=0, weight=std::exp(-100*q);
        for(int k=0;k<length;++k) {
            // Evaluate exp(-rate)*(state+inc) using expm1(-rate).
            real previous=state[k]+inc;
            state[k]=previous-loss[k]*previous;
            total+=weight*coeff[k]*state[k];
            weight*=ratio;
        }
        real history=total*(1-q)/(panels*std::tgamma(q));
        inc=((j/unit-B)*D-history)/(1+D);
        B+=inc;
    }
    return (B-std::sqrt((real)N))*std::sqrt((real)N);
}

int main() {
    std::cout << "N,f_N,scaled_d1_5,scaled_d1_6,absolute_gap,centered_d1_6,secant_d1_6\n"
              << std::setprecision(17);
    real last=0, f_last=0;
    for (int p : {5,7,8,9,11,13,14,16,18,20,22}) {
        const int N=1<<p;
        const real f=std::log(std::log(N/T)/std::log(1/T));
        const real a=solve(N,5), b=solve(N,6);
        std::cout << N << ',' << f << ',' << a << ',' << b << ','
                  << std::abs(a-b) << ',' << b-alpha*ell*f << ',';
        if (last!=0) std::cout << (b-last)/(f-f_last);
        std::cout << std::endl;
        last=b;
        f_last=f;
    }
}
