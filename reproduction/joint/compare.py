"""Calculate both two-step predictions and check raw data on all 36 matched cases."""
from shared import (np,math,read,write,here,cases,ks,inputs,init,G,u,W,I0,d,K,C0,phi,
                    norm1,rhs,wt,coef,direct,j0)
from scipy.special import digamma
import statistics,sys,hashlib,json

def infer(b1,b2,h,lam):
    """Input: two L1 means, h and known parameters. No access to the law beyond alpha."""
    assert b1>0 and b2>0
    alpha=.5
    L=-math.log(h)
    step=math.gamma(2-alpha)*h**alpha
    wi=W@I0
    l=lam*u*wi/(1+.2*wi)
    # Eliminate S,R from the first update using mass conservation.
    I1=(I0+step*l)/(1+step+step*l*(1+step/(1+step)))
    j=(G@I1).mean()
    def fun(q):
        return (2-2**(1-q))*b1+math.gamma(2-q)*h**q*(j-b2)-b2
    lo,hi=alpha-.3/L,alpha+.3/L
    flo,fhi=fun(lo),fun(hi)
    if not (0<lo<hi<1 and flo>0>fhi and j>b2):raise ValueError('invalid bracket')
    # D_h decreases on the bracket. This lower bound for -fun' uses the
    # minima of D_h and L+digamma(2-q), and the maximum of k_1'(q).
    slope=math.gamma(2-hi)*h**hi*(L+digamma(2-hi))*(j-b2)-2**(1-lo)*math.log(2)*b1
    if not slope>0:raise ValueError('monotonicity inconclusive')
    for _ in range(64):
        mid=(lo+hi)/2.
        if mid==lo or mid==hi:break
        value=fun(mid)
        if value>0:lo=mid
        elif value<0:hi=mid
        else:lo=hi=mid;break
    q=(lo+hi)/2
    return dict(j1_recovered=j,M=b2/b1-(2-math.sqrt(2)),q_rec=q,Minv=h**(q-alpha),
                root_res=abs(fun(q)),slope_lower=slope,left=flo,right=fhi)
def pred(m,z):
    assert m>0
    r=math.sqrt(z*z+4*K*C0*m*m)
    amp=(r-z)/(2*K) if z<=0 else 2*C0*m*m/(r+z)
    assert abs(K*amp**2+z*amp-C0*m*m)<1e-13
    # The L1 coefficient sequence up to the analytical cutoff J_(1/2).
    n=76
    G0=math.sqrt(math.pi)/2
    hist=-np.diff(wt(.5,n))
    c=np.zeros(n)
    c[0]=G0
    for j in range(1,n):
        c[j]=G0*m+hist[:j]@c[j-1::-1]
    vals=abs(c-m*np.sqrt(np.arange(1,n+1))/G0)
    return amp,vals.max(),int(vals.argmax())+1

def key(r):return r['law'],int(r['k']),int(r['z'])
def raw(name):
    data=read(here/name)
    assert len(data)==len(cases) and set(map(key,data))==set(cases)
    return {key(row):{s:(float(v) if s not in ['law','block'] else v) for s,v in row.items()} for row in data}
def compare():
    far=raw('far.csv');short=raw('short.csv')
    rows=[]
    for case in cases:
        law,k,z=case
        h,T,lam=inputs(k,z)
        s,f=short[case],far[case]
        assert (f['T'],s['h'],s['N'],f['tau'],s['lam'],f['lam'])==(T,h,1/h,1,lam,lam)
        b1,b2=s['b1'],s['b2']
        # Independent check of the first two direct updates.
        prefix=direct(law,h,2,lam)
        assert np.max(abs(prefix[1:,3].mean(axis=1)-[b1,b2]))<1e-14
        assert abs((G@prefix[1,1]).mean()-s['j1'])<1e-14
        assert abs(s['norm1']-norm1)<1e-14 and abs(norm1-.204)<1e-14
        normlam=abs(rhs(init,init,lam)).max()
        assert abs(normlam-s['normlam'])<1e-14
        assert max(f['mass'],f['prefix_gap'],f['grid_delta'],s['mass'],s['eqerr'])<1e-11
        assert max(f['res_half'],f['res_end'])<1e-12
        assert abs(f['Z']-f['Z_fine'])<1e-10
        assert s['gap_finest']<s['gap_fine']<5e-7 and s['gap_finest']<3e-8
        for suffix in ('coarse','fine','finest'):
            assert s['refres_'+suffix]<3e-13 and s['mass_'+suffix]<1e-11
        predvals=infer(b1,b2,h,lam)
        qe=abs(predvals['q_rec']-phi(b1,law))
        assert qe<5e-14 and abs(predvals['j1_recovered']-s['j1'])<1e-14
        Z=f['Z'];E=s['E_finest']
        assert E==max(s[n] for n in ['E1','E2','E3','E4','E_tail'])
        assert abs(E-s['E_fine'])<=s['scaled_gap_finest']+1e-13
        assert abs(s['E_coarse']-s['E_fine'])<=s['scaled_gap_fine']+1e-13
        assert E-s['second_largest']>2*s['scaled_gap_finest']
        assert s['peak_finest']==s['peak_fine']==s['peak_coarse']
        row=dict(law=law,k=k,z=z,h=h,T=T,lam=lam,b1=b1,b2=b2,**predvals,
                 order_diff=qe,m_h=h**(phi(math.sqrt(h),law)-.5),Z=Z,E=E,
                 E_at_lambda=E*norm1/normlam,jmax=int(s['peak_finest']),
                 direction=f['direction'])
        for name in ('M','Minv','m_h'):
            zh,eh,j=pred(row[name],z)
            row.update({'Z_'+name:zh,'E_'+name:eh,'Z_pct_'+name:100*abs(zh/Z-1),
                        'E_pct_'+name:100*abs(eh/E-1),'j_'+name:j,
                        'E_pct_lam_'+name:100*abs(eh/row['E_at_lambda']-1)})
        rows.append(row)
    return rows,far,short

def summary(rows):
    groups=[('k'+str(k),[x for x in rows if x['k']==k]) for k in ks]
    groups+=[(law,[x for x in rows if x['law']==law]) for law in 'ABC']
    groups+=[('z'+str(z),[x for x in rows if x['z']==z]) for z in [-1,0,1]]
    groups.append(('all',rows))
    out=[]
    for name,g in groups:
        line=dict(group=name,count=len(g),max_direction=max(x['direction'] for x in g))
        for ob in ('Z','E'):
            for fac in ('M','Minv'):
                vals=[x[ob+'_pct_'+fac] for x in g]
                line[ob+'_median_'+fac]=statistics.median(vals)
                line[ob+'_max_'+fac]=max(vals)
            line[ob+'_improved']=sum(x[ob+'_pct_Minv']<x[ob+'_pct_M'] for x in g)
        out.append(line)
    return out

def check(name,rows):
    saved=read(here/name)
    assert len(saved)==len(rows)
    for old,new in zip(saved,rows):
        assert old.keys()==new.keys()
        for k,v in new.items():
            if isinstance(v,str):assert old[k]==v
            else:assert abs(float(old[k])-v)<2e-10*max(1,abs(v)),(name,k,v,old[k])

def table(tally):
    lines=[]
    for rec in tally:
        name=rec['group']
        if name not in ['k'+str(k) for k in ks]+['all']:continue
        if name=='all':lines.append(r'\midrule')
        tag=name[1:] if name!='all' else 'All'
        cells=[tag]
        for ob in ('Z','E'):
            cells.extend(f"{rec[ob+'_median_'+f]:.2f}" for f in ('M','Minv'))
            cells.append(str(rec[ob+'_improved'])+'/'+str(rec['count']))
        lines.append(' & '.join(cells)+r' \\')
    return '\n'.join(lines)+'\n'

def claims(rows,tally,f,s):
    """Check the numerical statements beside the table, including roundoff."""
    stats={x['group']:x for x in tally}
    for k in ks:
        group=stats['k'+str(k)]
        assert group['count']==9
        for obs in ('Z','E'):
            assert group[obs+'_median_Minv']<group[obs+'_median_M']
    assert stats['z1']['Z_improved']==12 and stats['z-1']['Z_improved']==1
    assert stats['z-1']['E_improved']==11
    assert [format(stats['k10'][obs+'_max_'+pred],'.2f') for obs in ('Z','E')
            for pred in ('M','Minv')]==['8.12','3.99','7.72','6.52']
    assert [format(stats[k]['max_direction'],'.3g') for k in ('k4','k10')]==['0.201','0.0248']
    assert all(r['jmax']==1 and r['order_diff']<1e-14 for r in rows)
    assert max(r['gap_finest'] for r in s.values())<5.5e-10
    assert max(max(r['res_half'],r['res_end']) for r in f.values())<1e-14
    ctr=read(here/'control.csv')
    assert [tuple(int(r[k]) for k in ('p','M','L','Gauss')) for r in ctr]==[
        (4,16,80,10),(5,24,88,14),(5,32,96,16)]
    a,b,c=(float(r['max_reference_error']) for r in ctr)
    assert 0<c<b<a<1e-7 and c<1e-10
    assert all(0<=float(r[k])<1e-12 for r in ctr for k in ('nonlinear_residual','mass_error'))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    rows,f,s=compare()
    tally=summary(rows)
    for filename,records in [('joint.csv',rows),('summary.csv',tally)]:
        if '--check' in sys.argv:check(filename,records)
        else:write(here/filename,records)
    if '--check' in sys.argv:
        claims(rows,tally,f,s)
        assert hashlib.sha256(table(tally).encode()).hexdigest()==json.loads((here.parent/'generated_hashes.json').read_text())['joint/rows.tex']
    else:
        (here/'rows.tex').write_text(table(tally))
    for dic,keys in [(f,['grid_delta','res_half','res_end','prefix_gap','mass']),
                     (s,['gap_fine','gap_finest','scaled_gap_finest','eqerr','mass','refres_finest'])]:
        print({q:max(x[q] for x in dic.values()) for q in keys})
    print('peak indices',sorted(set(x['jmax'] for x in rows)))
    print('max order discrepancy',max(x['order_diff'] for x in rows))
    for group in tally:
        print(group['group'],*(round(x,4) for x in list(group.values())[1:]))
