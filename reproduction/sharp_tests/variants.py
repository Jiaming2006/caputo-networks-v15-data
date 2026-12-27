"""Replace order laws in temporary copies of the two-node solver for additional experiments."""
from pathlib import Path
ALT = """          t+=log(2.); double C=0.1427877548404481;
          q+=C/t+.05/(t*t); dqb=(C+.1/t)/(bb*t*t);
"""
LOWER = """      double r=-log(bb)-logtime*.5;
      double dqb=0;
      if(r>4 && law=='B'){
        double u=r-4, cut=1.,dcut=0.;
        if(u<1.){
          cut=pow(u,6)*(462-1980*u+3465*u*u-3080*pow(u,3)+1386*pow(u,4)-252*pow(u,5));
          dcut=2772*pow(u*(1-u),5);
        }
        double G=tgamma(1.5),beta=.23*G, om=2*M_PI/log(2.);
        double ph=om*(r+log(beta-G*exp(-r)));
        double F=1.-cos(ph),dF=sin(ph)*om*beta/(beta-G*exp(-r));
        q+=cut*F/(r*r*r);
        dqb=-((dcut-3*cut/r)*F+cut*dF)/(bb*r*r*r);
      }
"""
DISCRETE = """ if(law==3){if(b==0)return .7;double t=log(4./b);return .7+0.1427877548404481/t+.05/(t*t);}"""

LOWER_DISC = """
 if(law==0||b==0.)return .5;
 double r=-log(b);
 if(r<=4.)return .5;
 double u=r-4.,cut=1.;
 if(u<1.)cut=pow(u,6)*(462.-1980.*u+3465.*u*u-3080.*pow(u,3)+1386.*pow(u,4)-252.*pow(u,5));
 double G=tgamma(1.5),beta=.23*G,om=2*M_PI/log(2.);
 double ph=om*(r+log(beta-G*b));
 return .5+cut*(1.-cos(ph))/(r*r*r);
"""

def adapt(work,which):
 p=Path(work)/'collocation.cpp'
 s=p.read_text()
 if which=='alt':
  a=s.index("          double den=1+2*bb*scale;")
  b=s.index("      }else if(single&&t<=3)")
  s=s[:a]+ALT+s[b:]
  q=Path(work)/'disc'/'solve.cpp'
  t=q.read_text()
  old=" if(law==3) return .7+.4*b/(1.+2.*b);"
  assert old in t
  q.write_text(t.replace(old,DISCRETE))
 else:
  assert which=='lower'
  a=s.index('      double t=(single?')
  b=s.index('      dq[4]')
  s=s[:a]+LOWER+s[b:]
  q=Path(work)/'disc'/'solve.cpp'
  t=q.read_text()
  a=t.index(' if(law==3)')
  b=t.index('\n}',a)
  q.write_text(t[:a]+LOWER_DISC+t[b:])
 p.write_text(s)

def scaled_stopping(work):
    """Account for rounding of the frozen order in the factor exp(q log t)."""
    p=Path(work)/'collocation.cpp'
    s=p.read_text()
    old='if(it>0 && mx<7.e-14*sz)'
    new='if(it>0 && mx<(7.e-14+2.*numeric_limits<double>::epsilon()*abs(log(b)+logtime))*sz)'
    assert old in s
    p.write_text(s.replace(old,new))
