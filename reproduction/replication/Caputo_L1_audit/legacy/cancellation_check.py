"""Re-evaluate both first-step differences versus the continuous leading terms.
The nominal first coefficient discrepancy equals -G delta/(1+delta) <0 at all finite h.
This calculation does not provide true continuous-solution errors.
"""
from pathlib import Path
import mpmath as mp
import csv
if not __debug__: raise RuntimeError('Assertions disabled.')
base=Path(__file__).resolve().parent
cols=['order','minus_log10_h','D1_high_precision','D2_high_precision','D1_old','D2_old','D1_rounded_to_zero','D1_sign_flipped','D1_unreliable_relative']
zeros=flips=bad=0
with (base/'original/cancellation.csv').open() as src, (base/'cancellation_reliable.csv').open('w',newline='') as dst, mp.workdps(300):
    rows=csv.DictReader(src); out=csv.writer(dst);out.writerow(cols)
    for row in rows:
        a=mp.mpf(row['order']); j=int(row['minus_log10_h']);h=mp.mpf(10)**(-j)
        G=mp.gamma(2-a); ell=-a*mp.log(G*mp.gamma(1+a))
        d=G*h**a; b1=d/(1+d)
        D1=-G*b1
        assert abs(D1-(b1/h**a-G))<mp.mpf('1e-290')
        r=1/(1+b1+b1*b1)
        q2=a+ell/max(3,-mp.log(b1))
        d2=mp.gamma(2-q2)*h**q2
        b2=((2-2**(1-q2))*b1+d2*r)/(1+d2)
        D2=b2/h**a-G*2**a
        a1=mp.mpf(row['diff1_vs_leading']);a2=mp.mpf(row['diff2_vs_leading'])
        assert D1<0 and D2<0 and abs(a1-D1)<mp.mpf('1e-14') and abs(a2-D2)<mp.mpf('1e-12')
        z=int(a1==0);s=int(a1>0);u=int(abs(a1/D1-1)>mp.mpf('1e-6'))
        zeros+=z;flips+=s;bad+=u
        out.writerow([row['order'],j,mp.nstr(D1,48),mp.nstr(D2,48),row['diff1_vs_leading'],row['diff2_vs_leading'],z,s,u])
print('D1 in archive: rounded to zero:',zeros,'wrong sign:',flips,'relative discrepancy above 1e-6:',bad)
