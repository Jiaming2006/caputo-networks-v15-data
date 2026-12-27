"""Paired check of the two published-model law shapes in a new three-node critical case."""
from critical import run
import numpy as np
import csv
from pathlib import Path
rows=[]
for n in (512,2048,8192,16384):
    a=run('slow',n,4.,0.)
    b=run('exponential',n,4.,0.)
    assert np.isclose(a['A'],b['A'])
    rows.append(dict(N=n,T=4*n,A=a['A'],rational=a['scaled'],exponential=b['scaled'],
                     rational_err_pct=a['rel_pct'],exponential_err_pct=b['rel_pct'],
                     gap_over_limit_pct=100*abs(a['scaled']-b['scaled'])/a['A']))
with Path(__file__).with_name('paired.csv').open('w',newline='') as file:
    wr=csv.DictWriter(file,fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
