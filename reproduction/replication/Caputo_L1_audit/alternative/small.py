"""Cross-check the first eight nodes on the extra small-step grids."""
from compare import Curve,simulate,folder
import numpy as np
import math,csv

def augment(u):
    return np.c_[-u[:,:2]-u[:,2:4],u]

def check():
    raw={}
    with open(folder/'startup4.csv') as f:
        for row in csv.DictReader(f):
            law=row['law'];k=int(row['k']);z=int(row['z']);m=int(row['level']);j=int(row['j'])
            key=(law,k,z,m)
            if key not in raw: raw[key]=np.full((8,8),np.nan)
            if not np.isnan(raw[key][j-1,0]): raise ValueError((key,j,'duplicate'))
            raw[key][j-1,:]=[float(row[n]) for n in 'dS1 dS2 dI1 dI2 dR1 dR2 dB1 dB2'.split()]
    opts=[(l,k) for l in 'ABC' for k in (48,56,96,104,192,200)] + [('B',k) for k in range(58,73,2)]
    if len(raw)!=len(opts)*3*3: raise ValueError(len(raw))
    cols=['law','k','z','level','max_diff_scaled','max_diff_err','peak_alt','peak_Radau',
          'separation_Radau','lambda_rounded','E2_alt','E3_alt','E2_Radau','E3_Radau']
    rows=[]
    for l,k in opts:
        tf=36 if k in (48,56) else 84 if k in (96,104) else 180 if k in (192,200) else 52
        for z in (-1,0,1):
            loss=z*2**(-k*.5)
            ref=Curve(l,loss,2**(k-tf),-k*math.log(2),m=8,d=6,depth=110)
            r=augment(ref.eval(np.arange(1.,9.)))
            d=augment(simulate(l,k,z,1,8,.22))
            er=np.abs(r-d).max(1)/.4
            sep=np.sort(er)[-1]-np.sort(er)[-2]
            for m in (16,32,64):
                u=raw[l,k,z,m]
                if not np.all(np.isfinite(u)): raise ValueError((l,k,z,m))
                ea=np.abs(u-d).max(1)/.4
                diff=np.max(abs(u-r))
                gap=np.max(abs(er-ea))
                rows.append([l,k,z,m,diff,gap,1+np.argmax(ea),1+np.argmax(er),sep,int(loss!=0 and 1-loss==1),
                             *ea[1:3],*er[1:3]])
    with (folder/'small_compare.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)
    for m in (16,32,64):
        a=[x for x in rows if x[3]==m]
        print(m,'max scaled diff',max(x[4] for x in a),'max error diff',max(x[5] for x in a),
             'count peak mismatch',sum(x[6]!=x[7] for x in a),'min observed separation',min(x[8] for x in a))
        if m==64:
            if max(x[4] for x in a)>1e-7 or any(x[6]!=x[7] for x in a): raise ValueError(m)

if __name__=='__main__':check()
