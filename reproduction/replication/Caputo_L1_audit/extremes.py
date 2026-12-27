"""Extra stability check of the extremely long time coordinate transformation and phase.
Use different polynomial degree, panel ratio and initial mesh depth.
"""
from experiment import *
def check(r):
    k=int(r['k']);z=float(r['z']);a=float(r['alpha']);t=2.**(2*k)
    loss=z*2.**(-a*k)
    sol=Curve(r['law'],loss,t,m=7,d=7,depth=127)
    Z=sol.end[0]*2**(k*a)
    e=abs(float(r['Z'])-Z)
    assert e<2e-10,(r['tag'],e)
    return dict(tag=r['tag'],Z6=r['Z'],Z7=Z,abs_delta=e,rel_delta=e/Z,loss=loss)
if __name__=='__main__':
    records=[r for f in ['paired','extended'] for r in csv.DictReader(open(data/(f+'.csv'))) if r['group'] in ('tiny','extended') or (r['group']=='main' and int(r['k'])==20)]
    with ProcessPoolExecutor(max_workers=int(os.getenv('NPROC','3'))) as pool:rows=list(pool.map(check,records))
    write_dic('extremes',rows)
    print(len(rows),max(x['abs_delta'] for x in rows))
