"""Read the Caputo_L1_audit tables, preserving the identity of each experiment."""
from pathlib import Path
import sys, csv
base=Path(__file__).resolve().parent
audit=Path(sys.argv[1]).resolve()
def read(path):
    with (audit/path).open() as f:
        return list(csv.DictReader(f))
def write(path, rows, columns=None):
    with (base/path).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns.split() if columns else rows[0].keys(),extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
def selected(r):
    return (r['group'] in ('main','extended','window') or
      (r['group']=='peak' and float(r['z'])==0) or
      (r['group']=='tiny' and float(r['z'])==0 and r['law']=='C'))
unique=read('data/unique_cases.csv')
short=[r for r in unique if selected(r)]
assert len(short)==194
write('continuous.csv',short,'tag group law k z c h alpha N Tf T b1 b2 M mh Z direction Enorm nstar E1 E2 E3 E4 refine_peak_delta Zgap')
write('identifiers.csv',read('data/same_step.csv'),'tag law k z c h T Nlong alpha Z_cont')
write('positive.csv',read('legacy/manufactured.csv'))
write('crosscheck.csv',[r for r in read('alternative/compare.csv')+read('alternative/compare24.csv') if r['level']=='96'],
      'law k z j degree level Z_abs_delta E_abs_delta max_abs_delta')
write('peak_check.csv',[r for r in read('alternative/small_compare.csv') if r['level']=='64' and r['law']=='B' and float(r['z'])==0 and 58<=int(r['k'])<=72],
      'law k z level max_diff_err peak_alt peak_Radau E2_alt E3_alt E2_Radau E3_Radau')
write('direct.csv',read('data/stress.csv'),'tag Nlong short_N Z_direct Enorm nstar radicand EfromZ_disc relative_deviation')
