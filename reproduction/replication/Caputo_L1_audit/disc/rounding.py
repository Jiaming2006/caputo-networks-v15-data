"""High precision sensitivity check when binary64 rounds lambda to 1.
Retain the original (unscaled) equations; compare M against the central run."""
from highprecision import mp,original,csv,Path,product
mp.mp.dps=105
rows=[]
for law,k in product("ABC",(192,200)):
    central=original(law,k,0,8,86)
    for z in (-1,1):
        u=original(law,k,z,8,86)
        loss=z*mp.power(2,-k/2)
        assert 1-float(loss)==1.
        u.update(loss=mp.nstr(loss,50),M_at_one=central['M'],M_minus_central=mp.nstr(mp.mpf(u['M'])-mp.mpf(central['M']),10))
        assert 0 < abs(mp.mpf(u["M_minus_central"])) < mp.mpf("1e-56")
        rows.append(u)
with Path(__file__).with_name('rounding.csv').open('w',newline='') as s:
    w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(max(abs(mp.mpf(r['M_minus_central'])) for r in rows))
