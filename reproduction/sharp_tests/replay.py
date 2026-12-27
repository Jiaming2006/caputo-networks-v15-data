"""Rebuild all records under a temporary directory without editing archived data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, subprocess, os, shutil, csv, math
sys.dont_write_bytecode = True
from variants import adapt, scaled_stopping
base = Path(__file__).resolve().parent

def run(root, *args):
    subprocess.run(list(args), cwd=root, check=True)

def check(actual):
    ref = base / 'data' / actual.name
    if not ref.is_file():
        raise FileNotFoundError(ref)
    a = list(csv.reader(actual.open()))
    b = list(csv.reader(ref.open()))
    assert len(a) == len(b) and a[0] == b[0], actual
    for i, (r, s) in enumerate(zip(a, b)):
        assert len(r) == len(s)
        for j, (x, y) in enumerate(zip(r, s)):
            if x == y:
                continue
            key = a[0][j]
            if key in ('b1','b2','obs_gap','M','Minv','Mone','Mzero'):
                tol,rtol = 0, 2e-11
            elif key.startswith('R2_') or key.startswith('delta'):
                tol,rtol = 3e-8, 0
            else:
                tol,rtol = 2e-8, 1e-8
            if not math.isclose(float(x), float(y), abs_tol=tol, rel_tol=rtol):
                raise ValueError((actual.name, i, key, x, y))
    print('Matched', actual.name, len(a)-1, 'rows', flush=True)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, help='retain newly generated CSVs in a new directory')
    ap.add_argument('--test', choices=['lower','shift','alt','window','stopping','all'], default='all')
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit('Keep assertions enabled.')
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(base.parent / 'replication/Caputo_L1_audit',work/'Caputo_L1_audit')
        core = work / 'Caputo_L1_audit'
        for folder, test, record in [('lower', 'converse.py','converse.csv'),
                                     ('shift', 'shifted.py','shifted.csv'),
                                     ('stopping','stopping.py',None),
                                     ('alt', 'order07.py','altobs.csv'),
                                     ('window', 'twosides.py','newobs.csv')]:
            if args.test not in ('all',folder):
                continue
            version = work / folder
            shutil.copytree(core, version)
            if folder != 'window':
                adapt(version, 'lower' if folder in ('shift','stopping') else folder)
            if folder == 'shift':
                scaled_stopping(version)
            run(version, 'bash', 'build.sh')
            run(version, sys.executable, '-B', '-c',
                'import sys,runpy; sys.path.insert(0,"."); sys.path.insert(0,sys.argv[2]); runpy.run_path(sys.argv[1])',
                str(base / test), str(base))
            if record is None:
                continue
            f = version / record
            if args.out is not None:
                shutil.copyfile(f, args.out / record)
            check(f)
