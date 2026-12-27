"""Recalculate both relative error conventions and check selected rounded tabular values."""
from pathlib import Path
import csv
base=Path(__file__).resolve().parent
def read(name):
    with (base/name).open(newline='') as s: return list(csv.DictReader(s))
if not __debug__: raise RuntimeError('Assertions disabled.')
with (base/'amplitude_denominators.csv').open('w',newline='') as f:
    wt=csv.writer(f)
    wt.writerow(['source','row_id','h','T','ell','z','Z','prediction','Z_prediction','abs_gap','pct_of_prediction','pct_of_measured_Z'])
    count=0
    for dataset,predictions in [('window',[('A','rel_pct'),('Auncorrected','err_uncorrected_pct')]),
                               ('phase',[('implicit','implicit_error_pct'),('phase_ignored','phase_ignored_error_pct')]),
                               ('projection',[('predicted',None)])]:
        for j,r in enumerate(read('recomputed/'+dataset+'.csv'),1):
            for key,ref in predictions:
                val=float(r['scaled']); pred=float(r[key])
                assert min(val,pred)>0
                gap=abs(val-pred)
                a=100*gap/pred; b=100*gap/val
                if ref: assert abs(float(r[ref])-a)<1e-11
                wt.writerow([dataset,j,r.get('h','4.0'),r['T'],r.get('ell','0' if dataset=='projection' else ''),r.get('z','0'),val,key,pred,gap,a,b]); count+=1
    assert count==116
A=['0.143135 0.139933 2.29 31.72','0.127266 0.123776 2.82 8.25','0.116799 0.113251 3.13 6.95',
    '0.119384 0.113251 5.42 4.89','0.099862 0.095809 4.23 28.09','0.094041 0.090746 3.63 34.14']
B=['-7.7850e-03 -0.03144647','-7.8533e-05 -0.02522697','-7.8540e-09 -0.03154283']
C=['0.05592259 0.00156583 0.452078','0.05819677 0.00076850 0.476237','0.05935970 0.00038076 0.488197','0.05994705 0.00018952 0.494122']
p=read('recomputed/phase.csv')
assert [f"{float(p[j]['scaled']):.6f} {float(p[j]['implicit']):.6f} {float(p[j]['implicit_error_pct']):.2f} {float(p[j]['phase_ignored_error_pct']):.2f}" for j in (3,5,6,10,12,13)]==A
b=read('cancellation_reliable.csv')
assert [f"{float(b[j]['D1_high_precision']):.4e} {float(b[j]['D2_high_precision']):.8f}" for j in (7,8,9)]==B
c=read('recomputed/positive_solution.csv')
assert [f"{float(c[j]['scaled_max_error']):.8f} {float(c[j]['scaled_endpoint_error']):.8f} {float(c[j]['observed_order']):.6f}" for j in (2,4,6,8)]==C
assert float(read('recomputed/exact_solution.csv')[-1]['scaled_max_error']).__format__('.8f')=='0.23978822'
print('Recalculated 116 percentage pairs. Rounded values in 6+3+4 table rows and the final exact-solution coefficient agree.')
