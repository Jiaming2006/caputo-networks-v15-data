"""Validate complete archive layout and compare every field with >=80 digit decimal arithmetic."""
import csv, decimal, hashlib, itertools
from pathlib import Path
from decimal import Decimal as D
decimal.getcontext().prec = 95
base = Path(__file__).resolve().parent
old, new = [base / s for s in ('original','recomputed')]
nrows = dict(cancellation=21,exact_solution=9,half_order_certificate=29,high_precision=105,
             kernel_bounds=132,phase=14,positive_solution=9,projection=16,pulses=12,startup=24,
             strict_gaps=999,unbounded_step=6,window=36)
expect = {name+'.csv' for name in nrows}
assert {x.name for x in old.glob('*.csv')} == {x.name for x in new.glob('*.csv')} == expect
if not __debug__: raise RuntimeError('Enable assertions.')
def checked(path):
    with path.open(encoding='utf-8',newline='') as f:
        header,*rows = list(csv.reader(f))
    assert len(header)==len(set(header)) and len(rows)==nrows[path.stem]
    assert all(len(header)==len(r) for r in rows)
    assert len(rows)==len(set(map(tuple,rows)))
    assert sum(s=='' for r in rows for s in r)==int(path.stem in ['exact_solution','positive_solution'])
    return header,rows
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
eq=0; nfield=0; ndata=0; nbad=0
with (base/'comparison.csv').open('w',newline='') as stream:
    w=csv.writer(stream)
    w.writerow(['file','rows','fields_including_blanks','unequal_fields','abs_tol','rel_tol',
                'largest_absolute_difference','column_at_largest','row_at_largest','original_sha256','recomputed_sha256'])
    for fname in sorted(expect):
        h0,r0=checked(old/fname); h1,r1=checked(new/fname)
        assert h0==h1
        maxdiff=D(0); maxloc=['','']; count=0
        # Interval integers must coincide. High-precision calculations permit tiny library-dependent roundoff.
        if fname=='half_order_certificate.csv': atol=rtol=D(0)
        elif fname in ['high_precision.csv','kernel_bounds.csv']: atol=D('1e-54'); rtol=D('1e-19')
        else: atol=D('5e-10'); rtol=D('5e-11')
        for j,(r,s) in enumerate(zip(r0,r1),start=1):
            for col,a,b in zip(h0,r,s):
                nfield+=1
                if a=='':
                    assert b=='' and col=='observed_order' and j==1
                    continue
                ndata+=1
                x,y=D(a),D(b)
                assert x.is_finite() and y.is_finite()
                diff=abs(x-y)
                if diff>0: count+=1
                if diff>maxdiff: maxdiff=diff; maxloc=[col,j]
                err=atol+rtol*max(abs(x),abs(y))
                if diff>err:
                    nbad+=1
                    if nbad<=8: print('Mismatch',fname,j,col,x,y)
        eq+=int(sha(old/fname)==sha(new/fname))
        w.writerow([fname,len(r0),len(h0)*len(r0),count,atol,rtol,maxdiff,*maxloc,sha(old/fname),sha(new/fname)])
print('CSVs',len(nrows),'identical files',eq,'rows',sum(nrows.values()),'numeric fields',ndata,'failures',nbad)
assert nbad==0
