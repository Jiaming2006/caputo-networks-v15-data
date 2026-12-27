"""Check the near-critical stiff case with the original stricter stopping rule."""
import csv
from pathlib import Path
from math import log
from concurrent.futures import ThreadPoolExecutor
from reference import Curve

with open(Path(__file__).resolve().parent/'data'/'shifted.csv') as f:
    ref = [r for r in csv.DictReader(f) if int(r['k'])==384 and int(r['panels'])==12]


def test(config):
    z,m = config
    row = next(r for r in ref if int(r['z'])==z and (z==0 or float(r['c'])==0.25))
    T = float(row['c'])*2.**768
    loss = z*T**(-.25)
    R = 192*log(2)
    Z0 = T**.25*Curve('A',loss,T,m=m,d=7,depth=116).end[0]
    Z1 = T**.25*Curve('B',loss,T,m=m,d=7,depth=116).end[0]
    measured = R**2*(Z1-Z0)
    gap = abs(measured-float(row['R2_delta_Z']))
    print('Original stopping rule, z, c, panels/octave, scaled difference, deviation',
          z,row['c'],m,measured,gap,flush=True)
    assert gap < 1e-8


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(test, [(1,10),(1,14),(0,10)]))
