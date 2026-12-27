"""First-row alignment in the two-node network. Run with Python 3 and mpmath.
The output tests the scalar design equations, not the network trajectories.
"""
import mpmath as mp


def designs(z, dps):
    with mp.workdps(dps):
        a, p = mp.mpf("0.5"), mp.mpf("0.25")
        K, bv = mp.mpf("1.875"), mp.mpf("0.75")
        c, c1 = mp.mpf("-0.1"), mp.mpf("0.16")
        C0 = mp.mpf("0.3") / mp.sqrt(mp.pi)
        G = mp.gamma(2-a)
        beta = G * mp.mpf("0.23")
        m = mp.exp(-c/a)
        A = (mp.sqrt(z*z+4*K*C0*m*m)-z)/(2*K)
        theta0 = (bv*A/beta)**(1/p)
        B = C0*m*m/(2*K*A+z) * (c*mp.digamma(1-a) - (c*mp.log(bv*A)+c1)/p)
        result = [theta0, B/A]
        for k in (36, 72, 144):
            h = mp.mpf(2)**(-k)
            b = beta*h**a/(1+G*h**a)
            r = -mp.log(b)
            u = c/r+c1/r**2

            def amplitude(x):
                return K*x*x+z*x - C0*mp.gamma(1-a)/mp.gamma(1-a-u)*(bv*x/b)**(-u/p)

            x = mp.findroot(amplitude, A)
            theta = (bv*x/b)**(1/p)*h*h
            T = theta/(h*h)
            # Recompute the implicit reference amplitude with the original
            # argument r_T(x) instead of prescribing its value at row one.
            def implicit(y):
                t = p*mp.log(T)-mp.log(bv*y)
                v = c/t+c1/t**2
                return K*y*y+z*y - C0*mp.gamma(1-a)*T**(-v)/mp.gamma(1-a-v)

            lower,upper = mp.mpf("0.8")*A,mp.mpf("1.2")*A
            assert implicit(lower)<0<implicit(upper)
            for _ in range(4*dps):
                y = (lower+upper)/2
                if implicit(y)<0: lower = y
                else: upper = y
            assert abs(y-x)+abs(p*mp.log(T)-mp.log(bv*y)-r)<mp.mpf(10)**(7-dps)
            result.append(theta)
        return result


if __name__=="__main__":
    mp.mp.dps = 85
    if not __debug__: raise SystemExit("Keep Python assertions enabled.")
    print("z   theta_infty   B/A   theta(2^-36)   theta(2^-72)   theta(2^-144)")
    for z in (-1,0,1):
        v,w = designs(z,50),designs(z,80)
        assert max(abs(q-r) for q,r in zip(v,w)) < mp.mpf("1e-45")
        print(z, *(mp.nstr(q,14) for q in w))
        if z==1:
            assert [int(mp.nint(t*10**8)) for t in w[:3]]==[22395657,-97610282,17105321]
