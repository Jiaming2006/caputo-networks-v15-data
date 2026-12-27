"""Independent finite-horizon self-convergence checks with full-state comparisons.
The reference trajectory is discrete and no approximation is labelled exact.
"""
from pathlib import Path
import csv
import numpy as np
from critical import run
T=8.
results=[]
for case in ['cycle','turn','slow']:
    path=[run(case,n,T/n,0.,return_path=True) for n in (64,128,256,512,1024,2048,4096,8192)]
    for j in range(len(path)-1):
        n=len(path[j])-1
        diff=np.abs(path[j]-path[j+1][::2])
        err=np.abs(path[j]-path[-1][::8192//n])
        results.append(dict(case=case,T=T,N=n,h=T/n,step_difference=float(diff.max()),
                            peak_time=float(diff.max(axis=1).argmax()*T/n),
                            ref_difference=float(err.max()),end_ref_difference=float(err[-1].max())))
with Path(__file__).with_name('refinement.csv').open('w',newline='') as out:
    wr=csv.DictWriter(out,fieldnames=list(results[0]))
    wr.writeheader()
    wr.writerows(results)
for c in ('cycle','turn','slow'):
    vals=[r['step_difference'] for r in results if r['case']==c]
    print(c,vals,'last order',np.log2(vals[-2]/vals[-1]))
