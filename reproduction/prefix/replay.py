"""Solve a new growing-prefix example in a disposable copy of the two-node code."""
from pathlib import Path
import os,sys,shutil,csv,subprocess,math,tempfile
root=Path(__file__).resolve().parent
cont="""      double r=-log(bb)-.5*logtime, den=r+log1p(2*exp(-r));
      double center=8*log(2.);
      while(r>center+3.0)center*=2;
      double t=(r-2.35-center)/.65;
      double w=abs(t)<1 && law=='B'?1.-t*t:0.;
      double H=.02*pow(w,8), dH=-.32*t*pow(w,7)/.65;
      double dp=1/(1+2*exp(-r));
      q+=.02/den+H/(den*den*den);
      double dqb=(dp*(.02+3*H/(den*den))-dH/den)/(bb*den*den);
"""
disc="""
 if(b==0)return .5;
 double r=-log(b), den=r+log1p(2*b);
 double center=8*log(2.);
      while(r>center+3.0)center*=2;
      double t=(r-2.35-center)/.65;
 double w=(abs(t)<1 && law==1) ? 1-t*t:0;
 return .5+.02/den+.02*pow(w,8)/(den*den*den);
"""
with tempfile.TemporaryDirectory() as name:
    shutil.copytree(root.parent/'replication/Caputo_L1_audit',Path(name)/'Caputo_L1_audit')
    work=Path(name)/'Caputo_L1_audit'
    f=work/'collocation.cpp'
    s=f.read_text()
    new=s[:s.index('      double t=(single?')]+cont+s[s.index('      dq[4]'):]
    old='if(it>0 && mx<7.e-14*sz)'
    assert old in new
    f.write_text(new.replace(old,'if(it>0 && mx<(7.e-14+2.*numeric_limits<double>::epsilon()*abs(log(b)+logtime))*sz)'))
    f=work/'disc/solve.cpp';s=f.read_text();a=s.index(' if(law==3)')
    f.write_text(s[:a]+disc+s[s.index('\n}',a):])
    subprocess.run(['bash','build.sh'],cwd=work,check=True)
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']=env['OMP_NUM_THREADS']='1'
    env['PYTHONPATH']=str(work)
    subprocess.run([sys.executable,'-B',str(root/'measure.py')],cwd=work,check=True,env=env)
    file=root/'prefix.csv'
    if '--write' in sys.argv:
        file.write_bytes((work/'prefix.csv').read_bytes())
    else:
        a=list(csv.DictReader(file.open()));b=list(csv.DictReader((work/'prefix.csv').open()))
        assert len(a)==len(b)
        for r,s in zip(a,b):
            assert r.keys()==s.keys()
            for k in r:
                assert math.isclose(float(r[k]),float(s[k]),abs_tol=2e-8,rel_tol=1.e-10),(k,r[k],s[k])
        print('Matched all prefix tests.')
