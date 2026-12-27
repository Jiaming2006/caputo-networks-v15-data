// Full, direct L1 history in increments scaled by x = sqrt(h).
// Cyclic two-node graph. See README.md for all parameters.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using State = std::array<double,6>;  // I-I0, R, B, each divided by x

// Return the array of M means divided by x. A nonzero status means
// a domain error or a true law outside its imposed order interval.
extern "C" int simulate(int p, int M, int truth, double a, double *out) {
    const double L = p * std::log(2.0), x = std::exp2(-0.5*p);
    const double initial[] = {0.4, 0.1}, weight[] = {2, 0.5};
    std::vector<State> changes(M+1);
    std::vector<double> logs(M+1);
    for (int j=1; j<=M; ++j) logs[j]=std::log(double(j));
    State old{}, cur{};
    for (int n=1; n<=M; ++n) {
        double q = 0.5;
        if(n>1) {
            double r = 0.5*L - std::log(out[n-2]);
            if(r<=2) return 1;  // All experiments stay on the tail.
            if(truth) {
                q += (-0.10 + (0.16 + 0.04*std::sin(r)/r)/r)/r;
                if (!(0.4 <= q && q <= 0.6)) return 2;
            } else q = std::clamp(q+a/r, 0.2, 0.8);
        }
        // H_n y = y_(n-1) - sum_{j=1}^{n-1} a_j (y_(n-j)-y_(n-j-1)).
        State H=old;
        double prev=1;
        for (int j=1; j<n; ++j) {
            double next=std::exp((1-q)*logs[j+1]), w=next-prev;
            for (int u=0; u<6; ++u) H[u]-=w*changes[n-j][u];
            prev=next;
        }
        const double d = std::tgamma(2-q)*std::exp(-(q-0.5)*L);
        const double D = x*d;
        for(int m=0; m<2; ++m) {
            double y=initial[m]+x*old[m], Wy=weight[m]*(initial[1-m]+x*old[1-m]);
            double rate=Wy / ((1+0.2*Wy)*(1+0.3*x*old[4+m]));
            // S=1-I-R gives a two-variable linear solve.
            double A=1+D*(1+rate), B=D*rate, C=-D, E=1+D;
            double f=H[m]+d*(rate*(1-initial[m])-initial[m]);
            double g=H[2+m]+d*initial[m];
            cur[m]=(E*f-B*g)/(A*E-B*C);
            cur[2+m]=(A*g-C*f)/(A*E-B*C);
            cur[4+m]=(H[4+m]+d*(0.6*y+0.4*Wy))/(1+D);
        }
        out[n-1]=0.5*(cur[4]+cur[5]);
        if (!(out[n-1]>0 && std::isfinite(out[n-1]))) return 3;
        for(int u=0; u<6; ++u) changes[n][u]=cur[u]-old[u];
        old=cur;
    }
    return 0;
}
