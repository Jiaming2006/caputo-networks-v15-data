"""Validate the source distribution from the supplied numerical records.
Use --tail to also rebuild the large integer certificates.
Run on a fresh extraction, before modifying or rebuilding packaged files.
"""
import json, argparse, hashlib, os, shutil, subprocess, sys, tempfile
from pathlib import Path
if not __debug__:
    raise SystemExit('Run without -O')
root=Path(__file__).resolve().parent
def run(target,*args):
    subprocess.run([sys.executable,'-B',str(target),*args],cwd=target.parent,check=True)
def same(a,b):
    if a.read_bytes()!=b.read_bytes():raise RuntimeError('Mismatch in '+str(a))
expected = json.loads((root/'generated_hashes.json').read_text())
def same_generated(a,b):
    if hashlib.sha256(b.read_bytes()).hexdigest()!=expected[str(a.relative_to(root).as_posix())]:
        raise RuntimeError('Mismatch in generated file '+str(b))
def check(tail,records):
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):
        os.environ[k]='1'
    os.environ.pop('PYTHONOPTIMIZE',None)
    files=(root/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in files:
        h,rel=line.split('  ',1)
        if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=h:
            raise RuntimeError('Changed file '+rel)
    print('Verified',len(files),'file digests',flush=True)
    run(root/'experiment_code/replay.py','--check')
    run(root/'joint/compare.py','--check')
    run(root/'refinement/verify.py')
    run(root/'benchmark/run.py')
    run(root/'audit/check_claims.py')
    run(root/'multinoise/verify.py','--check')
    for name in ('signals','known','input_error'):
        run(root/'precision'/(name+'.py'),'--check')
    for script in ('explicit','single_audit','alignment'):
        run(root/'growtest'/(script+'.py'))
    if records:
        run(root/'prefix/replay.py')
        run(root/'growtest/run.py','--check')
        run(root/'growtest/targets.py')
        run(root/'growtest/single.py')
        run(root/'growtest/alignment_test.py')
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        for sub in ('experiment_code','graphs','refinement','tail','joint','replication','benchmark','precision','display','sharp_tests','prefix','growtest'):
            shutil.copytree(root/sub,temp/sub)
        (temp/'figures').mkdir()
        for script in ('compare','sensitivity','other_graphs','verify','display'):
            run(temp/'refinement'/(script+'.py'))
        for rows in ('primary.tex','coarse.tex'):
            same_generated(root/'refinement'/rows,temp/'refinement'/rows)
        run(temp/'display/plots.py')
        for rows in ('grids.tex','corrected.tex','noise.tex','lengths.tex','alignment.tex'):
            same_generated(root/'display'/rows,temp/'display'/rows)
        for fig in ('bias.pdf','fine.pdf','paired.pdf','separation.pdf','prefix.pdf','growing.pdf','effort.pdf'):
            data=(temp/'figures'/fig).read_bytes()
            assert data.startswith(b'%PDF-')
            print(fig,'byte match on this TeX installation:',hashlib.sha256(data).hexdigest()==expected['figures/'+fig])
        if tail:
            run(temp/'tail/certify.py')
            same(root/'tail/certificates.csv',temp/'tail/certificates.csv')
    print('PASS. Calculations based on the supplied trajectories. Full rerun instructions in README.md.')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tail',action='store_true')
    ap.add_argument('--records',action='store_true',help='Also solve the identical-record and growing noisy-record examples')
    opts=ap.parse_args()
    check(opts.tail,opts.records)
