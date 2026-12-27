"""Check the records and the analytic predictions, without rewriting data."""
from pathlib import Path
from math import exp, log, gamma, sin
from verify import read, close
import phase as m

base = Path(__file__).resolve().parent
rows = read("phase.csv")
assert {(r["h"],r["n"]) for r in rows} == {(h,2**i) for h in (.5,4.) for i in range(8,15)}
assert len(rows) == 14
found = 0
for row in rows:
    h,T,y,x,raw = (row[k] for k in ("h","T","scaled","implicit","phase_ignored"))
    close(h*row["n"],T)
    arg = m.p*log(T)
    r = arg-log(m.bv*x)
    assert r>3.
    close(m.K*x*x,m.C0*exp(-m.ampl*sin(r)/m.p))
    close(raw, m.u0*exp(-arg*m.ampl*sin(max(3.,arg))/max(3.,arg)/m.alpha))
    e,u = 100*abs(y/x-1),100*abs(y/raw-1)
    close(e,row["implicit_error_pct"])
    close(u,row["phase_ignored_error_pct"])
    if (h==.5 and T in (1024,4096,8192)) or (h==4. and T in (8192,32768,65536)):
        line = f"{h:g}&{T:g}&{y:.6f}&{x:.6f}&{e:.2f}\\%&{u:.2f}\\%"
        found += 1
assert found == 6
print("Phase samples, selected rows:",len(rows),found)
steps = read("startup.csv")
assert len(steps)==24
for row in steps:
    a,h,l = (row[k] for k in ("alpha","h","ell"))
    k = gamma(2-a)
    close(row["exact_discrete"],k/(1+.8*k*h**a))
    close(row["scaled_first_step"],row["exact_discrete"])
    close(row["limit_discrete"],k)
    close(row["limit_continuous"],exp(-l/a)/gamma(1+a))
pulses = read("pulses.csv")
assert len(pulses)==12
for row in pulses:
    assert row["nearest_log_query"]>row["half_width"]>0
    close(row["order_at_peak"],.8+.16/row["log_center"])
print("Initial coefficients, hidden pulses:",len(steps),len(pulses))
