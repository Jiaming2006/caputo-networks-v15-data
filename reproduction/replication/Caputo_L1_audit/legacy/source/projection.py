"""Change initial data on the same network. No fitted parameters."""
import csv
from pathlib import Path
import numpy as np
import window
make_original=window.setup

def simulate(i0,N):
    def changed(ell):
        params=list(make_original(ell))
        params[9]=np.array(i0,dtype=float)
        return tuple(params)
    window.setup=changed
    try:
        row=window.run(0.,N,4.,0.)
        return row
    finally:
        window.setup=make_original

if __name__=='__main__':
    with Path(__file__).with_name('projection.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(["N","T","initial_node","initial_amount","scaled","predicted","ratio_to_baseline","predicted_ratio"])
        for N in (512,2048,8192,16384):
            for k,(node,x) in enumerate([(2,.05),(2,.20),(1,.10),(3,.05)]):
                r=simulate(np.eye(3)[node-1]*x,N)
                if k==0:
                    base=r
                line=[N,r["T"],node,x,r["scaled"],r["A"],r["scaled"]/base["scaled"],r["A"]/base["A"]]
                print(*line,flush=True)
                w.writerow(line)
