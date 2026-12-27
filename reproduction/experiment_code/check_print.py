"""Check the numerical text and rounded displays against the underlying records.
Requires only the Python standard library. Assertions must be enabled.
"""
from pathlib import Path
import math, csv
from decimal import Decimal, getcontext
getcontext().prec = 75
here = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")
def read(name):
    with (here/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def records(name):
    rows = read(name)
    lookup = {r['tag']:r for r in rows}
    assert len(rows) == len(lookup)
    return lookup
def check(value, text):
    assert f"{float(value):.{len(text.split('.')[1])}f}" == text, (value,text)
def maximum(rows, key):
    return max(float(x[key]) for x in rows if x[key])
def ratio(a,b):
    return 100*abs(a-b)/abs(b)
raw,cont,matched = map(records,('continuous','continuous_metrics','matched_metrics'))
short, long = records('short_check'),records('matched_check')
assert raw.keys()==cont.keys()==short.keys() and long.keys()==matched.keys()
assert len(cont)==194 and len(long)==156
assert sum(int(r['N']) for r in raw.values())==276871040
assert sum(int(r['Nlong']) for r in read('identifiers'))==276480000
check(raw['tiny_C_56_0_1_36']['Z'],'0.343706')
check(raw['tiny_C_192_0_1_180']['Z'],'0.314782')
K=1.875
for r in list(cont.values())+list(matched.values()):
    m,z,Z,E=map(float,[r['M'],r['z'],r['Z'],r['Enorm']])
    a=.7 if r['law']=='D' else .5
    C=.3/math.gamma(1-a)
    # Rationalized root for the positive solution and an independent inverse.
    root=2*C*m*m/(math.sqrt(z*z+4*K*C*m*m)+z)
    assert abs(root-float(r['Zhat'])) < 3e-14
    assert abs(ratio(root,Z)-float(r['Zpct']))<1e-10
    assert abs(ratio(float(r['Ehat']),E)-float(r['Epct']))<1e-10
    assert float(r['diff_direct'])<3e-15
    if Z*(K*Z+z)>0:
        assert abs(math.sqrt(Z*(K*Z+z)/C)-float(r['MZ']))<1e-13
        assert abs(ratio(float(r['EfromZ']),E)-float(r['invpct']))<1e-10
    else:
        assert not r['MZ'] and not r['invpct']
for field in ['at_one','at_half','at_T']:
    assert maximum(long.values(),field) < 9.60e-15
cross=read('crosscheck')
assert len(cross)==144 and maximum(cross,'Z_abs_delta')<=4.52e-13
assert maximum(cross,'E_abs_delta')<=5.90e-10
primary = [r for r in raw.values() if r['group'] in ('main','extended')]
assert len(primary)==108
assert sum(int(cont[r['tag']]['jhat'])!=int(r['nstar']) for r in primary)==15
assert maximum([r for r in primary if r['k']=='24'],'direction')<=4.08e-5
for law,target in zip('ABCD',['0.49351','0.52190','0.49052','0.69995']):
    def error(k):
        r=raw[f'extended_{law}_{k}_0_1_0']
        return float(r['Enorm'])*.4*float(r['h'])**float(r['alpha'])
    check(.5*math.log2(error(22)/error(24)),target)
for c,target in zip([.25,1.,4.],['2.78','3.66','4.44']):
    rows=[r for r in cont.values() if float(r['k'])==16 and r['law']!='D' and float(r['c'])==c]
    assert len(rows)==27
    check(maximum(rows,'Zpct'),target)
target=[cont[r['tag']] for r in primary if r['k']=='24' and r['law']=='B']
check(maximum(target,'Zpct'),'2.27')
check(maximum(target,'plainpct'),'36.51')
tag='extended_B_24_-1_1_0'
for name,value in zip(('M','MZ','Ehat','EfromZ'),('0.838057','0.803387','0.075497','0.051578')):
    check(cont[tag][name],value)
for name,value in zip(('E1','E2','E3','Enorm'),('0.051247','0.066206','0.061778','0.066206')):
    check(raw[tag][name],value)
assert cont[tag]['jhat']=='2' and cont[tag]['jZ']=='3'
peak=sorted((r for r in raw.values() if r['group']=='peak'),key=lambda r:int(r['k']))
assert [int(r['nstar']) for r in peak]==[2]*3+[3]*5
check(1e6*(float(peak[3]['E3'])-float(peak[3]['E2'])),'2.03946')
assert float(next(r for r in read('peak_check') if int(r['k'])==64)['max_diff_err']) <1.52e-9
bad='diagonal_B_4_-1_1_0'
assert [t for t,r in matched.items() if not r['MZ']]==[bad]
check(matched[bad]['rad'],'-0.070479')
tag='scan_B_6_-1_0.25_0'
q=matched[tag]
check(q['Z'],'0.548417')
check(q['EfromZ'],'0.544646')
check(q['Enorm'],'0.122042')
check(q['invpct'],'346.28')
assert maximum(matched.values(),'invpct')==float(q['invpct'])
u=K*float(q['Z'])
check((2*u-1)/(2*(u-1)),'18.68')
direct=records('direct')[tag]
assert abs(float(q['Z'])-float(direct['Z_direct']))<4e-15
assert abs(float(q['Enorm'])-float(direct['Enorm']))<4e-14
pos=read('positive')
assert len(pos)==10 and all(int(x['peak'])==1 for x in pos)
check(pos[-1]['observed_order'],'0.503741')
for r,x,y in ((pos[0],'0.275554','0.960'),(pos[-1],'0.243684','2.955')):
    check(r['scaled_by_nu_f0'],x)
    check(r['scaled_by_alpha_f0'],y)
with (here.parent/'replication/Caputo_L1_audit/data/flags.csv').open(newline='') as flag:
    rounded={row['tag'] for row in csv.DictReader(flag) if row['short_lambda_rounded']=='1'}
    assert len(rounded)==12 and rounded.isdisjoint(raw) and rounded.isdisjoint(matched)
def legacy(fn):
    with (here.parent/'replication/Caputo_L1_audit/legacy'/(fn+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
constants={r['quantity']:r for r in legacy('minimax_constants')}
for name,text in [('m_2','0.76465004'),('F_2','0.02341175'),('m_global','0.76003252'),('F_global','0.02862206')]:
    r=constants[name]
    for endpoint in ('lo','hi'):
        val=Decimal(r[endpoint])/Decimal(r['denominator'])
        assert f'{val:.8f}'==text
r=legacy('recomputed/half_order_certificate')[2]
for field in ('lo_numerator','hi_numerator'):
    val=Decimal(r[field])/Decimal(r['denominator'])
    assert Decimal('-0.047054985')<val<Decimal('-0.047054984')
    for end in ('lo','hi'):
        coef=-val*Decimal(constants['G'][end])/Decimal(constants['G']['denominator'])
        assert f'{coef:.8f}'=='0.04170139'
print('PASS: Section 8 observations, percentage denominators, direct comparisons and Appendix D rounding.')

intervals=legacy('minimax_intervals')
assert list(map(lambda row:int(row['j']),intervals[:54]))==list(range(1,55))
for row in intervals[1:54]:
    for a in (4,6):
        low=5*int(row['A_lo'])-a*int(row['B_hi'])
        high=5*int(row['A_hi'])-a*int(row['B_lo'])
        assert low<=high and max(abs(low),abs(high))*1000<5*169*int(row['denominator'])
print("PASS: the two equal-error branches through step 54.")

# Heterogeneous graphs. Use the supplied records and the analytic first two
# updates. Rebuilding the trajectories is a separate numerical check.
def check_graph_print():
    from itertools import product
    root = here.parent / 'graphs'
    def load(name):
        with (root / (name + '.csv')).open(newline='') as f:
            return [{k: (v if k == 'law' else float(v)) for k,v in row.items()}
                    for row in csv.DictReader(f)]
    def close(x,y):
        assert math.isclose(x,y,rel_tol=2e-11,abs_tol=1e-12), (x,y)
    def dot(x,y):
        return math.fsum(a*b for a,b in zip(x,y))
    def spread(seq):
        seq = tuple(seq)
        return max(seq)-min(seq)
    rows = load('graph_results')
    steps = (8,10,12,14,16)
    assert len(rows) == 120
    assert {(r['d'],r['law'],r['k'],r['tau'],r['z']) for r in rows} == set(
        product((16,120),'AR',steps,(1,2),(-1,0,1)))
    for d in (16,120):
        R = range(d)
        nodes = [x for x in load('nodes') if x['d']==d]
        assert [x['i'] for x in nodes] == list(R)
        c, = (x for x in load('constants') if x['d']==d)
        with (root / f'W{d}.csv').open(newline='') as f:
            W = [list(map(float,line)) for line in csv.reader(f)]
        assert len(W)==d and all(len(row)==d for row in W)
        U = [[0 if i==j else (7+(5*i+1)%7)*(4+(13*i+7*j+3*i*j)%23)
              for j in R] for i in R]
        total = sum(map(sum,U))
        for i,j in product(R,repeat=2):
            close(W[i][j],d*U[i][j]/total)
            assert W[i][j]==0 if i==j else W[i][j]>0
        assert any(abs(W[i][j]-W[j][i])>1e-5 for i,j in product(R,repeat=2))
        close(sum(map(sum,W))/d,1.)
        Q,I,v,w,Hv = ([n[key] for n in nodes] for key in ('Q','I0','v','w','Hv'))
        Wv = [dot(row,v) for row in W]
        WI = [dot(row,I) for row in W]
        for i in R:
            close(Q[i],.65+.07*((7*i+2)%11))
            close(I[i],.06+.012*((3*i+4)%13))
            close(Hv[i],.6*v[i]+.4*Wv[i])
            close(Q[i]*Wv[i],c['rho']*v[i])
            close(sum(w[j]*Q[j]*W[j][i] for j in R),c['rho']*w[i])
        close(max(v),1.); close(dot(w,v),1.)
        assert min(w)>0 and min(v)>0 and spread(w)>1e-5
        assert spread(I[i]/v[i] for i in R)>1e-3
        assert spread(Hv[i]/v[i] for i in R)>.31
        close(c['Bstar'],.6+.4*max(map(sum,W)))
        assert c['Bstar']<1.15
        K = sum(w[i]*v[i]*(2*v[i]+.2*Wv[i]+.3*Hv[i]) for i in R)
        close(c['K'],K)
        for r in rows:
            if r['d'] != d:
                continue
            A = r['law']=='A'
            alpha = .5 if A else .94
            T = 2**r['k']
            h = 1/math.sqrt(T)
            lam = 1-r['z']*T**(-alpha/2)
            C0 = dot(w,I)/math.gamma(1-alpha)
            close(r['alpha'],alpha); close(r['T'],T); close(r['N']*r['tau'],T)
            close(r['h'],h); close(r['lam'],lam); close(r['C0'],C0); close(r['K'],K)
            D = math.gamma(2-alpha)*h**alpha
            L = [lam*Q[i]*WI[i]/(c['rho']*(1+.2*WI[i])) for i in R]
            I1 = [(I[i]+D*L[i])/(1+D+D*L[i]*(1+D/(1+D))) for i in R]
            b1 = D*(.6*sum(I)+.4*sum(WI))/(d*(1+D))
            q = .5-.09/math.log(2/b1) if A else .70+.24*.12/(.12+b1)
            E = math.gamma(2-q)*h**q
            j1 = (.6*sum(I1)+.4*sum(dot(row,I1) for row in W))/d
            b2 = ((2-2**(1-q))*b1+E*j1)/(1+E)
            close(r['b1'],b1); close(r['b2'],b2)
            close(r['M_h'],b2/b1-2+2**(1-alpha))
            close(r['M_limit'],math.exp(.18) if A else 1.)
            assert r['Z']>0
            for key,m in [('unit',1.),('limit',r['M_limit']),('proxy',r['M_h'])]:
                p = r['Z_'+key]
                assert p>0
                close(p*(K*p+r['z']),C0*m*m)
                close(r[key+'_pct'],100*abs(p-r['Z'])/r['Z'])
            close(r['direction'],max(r['dirI'],r['dirR'],r['dirB']))
            assert r['min_state']>=0 and r['max_B']<=c['Bstar']
            assert 0<r['qmin']<=r['qmax']<1
            assert r['direct_steps']==(r['N'] if r['k']<=10 else 512)
    assert sum(r['direct_steps']==r['N'] for r in rows)==48
    for law,qs,defects,pcts in (
        ('A',('0.4704','0.5000'),('0.222','0.0557'),('34.69','11.50')),
        ('R',('0.8297','0.9400'),('0.0415','0.00368'),('45.37','2.61'))):
        g = [r for r in rows if r['law']==law]
        check(min(r['qmin'] for r in g),qs[0]); check(max(r['qmax'] for r in g),qs[1])
        for key,values in [('direction',defects),('proxy_pct',pcts)]:
            maxima = [max(r[key] for r in g if r['k']==k) for k in steps]
            assert all(x>y for x,y in zip(maxima,maxima[1:]))
            check(maxima[0],values[0]); check(maxima[-1],values[1])
    for k,key,display in [(16,'limit_pct','15.05'),(12,'limit_pct','17.24'),(12,'unit_pct','13.95')]:
        check(max(r[key] for r in rows if r['law']=='A' and r['k']==k),display)
    for key,bound in [('mass_defect',3.3e-14),('prefix_diff',7.1e-15),
                      ('eq_residual',3.9e-16),('history_delta',2.8e-14)]:
        assert all(0<=r[key]<bound for r in rows)
    print('PASS: 120 directed graph runs, printed extrema, percentages and checks.')
check_graph_print()

# Independent checks on the measured perturbations via the implicit equation.
from itertools import product
noise = read('perturbations')
keyset={(int(r['k']),float(r['power']),int(r['sign1']),int(r['sign2'])) for r in noise}
assert len(noise)==40 and keyset==set(product([8,12,16,20,24],[.5,.75],[-1,1],[-1,1]))
for r in noise:
    v=raw[r['tag']]
    assert v['law']=='A' and float(v['z'])==0 and float(v['c'])==1
    h=float(v['h'])
    assert h==2**(-int(r['k'])) and float(r['eps'])==.01*h**float(r['power'])
    b1,b2,a,m=map(float,(r['b1obs'],r['b2obs'],r['alpha_est'],r['M_est']))
    assert 0.2<a<0.9 and abs(math.log(b1/(.23-b1))-math.lgamma(2-a)-a*math.log(h))<2e-13
    assert abs((m+2-2**(1-a))*b1-b2)<1e-14*b2
    assert abs(float(r['M_err'])-abs(m-float(v['M'])))<2e-14
    assert abs(float(r['alpha_err'])-abs(a-.5))<2e-14
    assert abs(float(v['mh'])-math.exp(.18*math.log(1/h)/(math.log(1/h)+2*math.log(2))))<2e-14
    for j in '12':
        assert float(r['b'+j+'obs'])==float(v['b'+j])+float(r['sign'+j])*float(r['eps'])
u=(here/'noise_rows.tex').read_text().splitlines()[1:6]
assert len(u)==5
for k,line in zip([8,12,16,20,24],u):
    fields=line.split('\\')[0].strip().split(' & ')
    assert len(fields)==7 and int(fields[0])==k
    records_k=[r for r in noise if int(r['k'])==k]
    base=raw[records_k[0]['tag']]
    check(base['mh'],fields[1]); check(base['M'],fields[2])
    for i,p in enumerate([.75,.5]):
        pairs=[r for r in records_k if float(r['power'])==p]
        for j,key in enumerate(['alpha_err','M_err']):
            check(maximum(pairs,key),fields[3+2*i+j])
check(.01*(3-math.sqrt(2)+math.exp(.18))/(.23*math.sqrt(math.pi)/2-.01),'0.14358')
print('PASS: all 40 deterministic perturbations and the two-step calibration table.')

smooth=read('slopes')
assert len(smooth)==10 and {(int(r['k']),r['law']) for r in smooth}==set(product([8,12,16,20,24],'RE'))
# Digamma(1.06) via recurrence to the right followed by the Bernoulli expansion.
u=21.06
dig=math.log(u)-.5/u-1/(12*u**2)+1/(120*u**4)-1/(252*u**6)+1/(240*u**8)-sum(1/(1.06+i) for i in range(20))
for r in smooth:
    k=int(r['k']); h=2.**-k; g=math.gamma(1.06); x=h**.94
    b1=.23*g*x/(1+g*x)
    q=.7+.24*(.12/(b1+.12) if r['law']=='R' else .55*math.exp(-b1/.045)+.45*math.exp(-b1/.32))
    l=5/26; d=x*g
    j1=(.4*(.4+l*d)+.7*(.1+l*d))/(1+d+l*d*(1+d/(1+d)))
    d2=math.gamma(2-q)*h**q
    b2=((2-2**(1-q))*b1+d2*j1)/(1+d2)
    for key,num in [('b1',b1),('b2',b2),('q',q),('J',.4*(.6*l-.4)+.7*(.9*l-.1))]:
        assert abs(num/float(r[key])-1)<1e-13
    slope=-2 if r['law']=='R' else -157/48
    assert abs(float(r['slope'])-slope)<1e-14
    M=Decimal(r['M'])
    cb=Decimal(2)**Decimal('.06')
    assert abs(Decimal(r['b2'])/Decimal(r['b1'])+cb-2-M)<Decimal('1e-33')
    val=float((M-1)/Decimal(str(x)))
    t=(val-g*(float(r['J'])/.23-2+2**.06))/(g*.23*(math.log(2)*2**.06-dig+math.log(h)))
    assert abs(t-float(r['adjusted']))<1e-13
    assert abs(val/(g*.23*math.log(h))-float(r['simple']))<1e-13
    for kind in ('simple','adjusted'):
        assert abs(abs(float(r[kind])-slope)-float(r[kind+'_error']))<2e-14
    if k==24:
        check(r['simple_error'],'0.4664' if r['law']=='R' else '0.5585')
        check(1e7*float(r['adjusted_error']),'3.593' if r['law']=='R' else '4.418')
print('PASS: 10 rational and exponential cases, direct elimination and slope corrections.')

# Third draft: recompute the paired table from the underlying trajectory data
# using the scalar recurrence, without loading reproduce.py or its coefficients.
def check_paired_table():
    g = math.gamma(1.5)
    def profile(m):
        a = [math.sqrt(j+1)-math.sqrt(j) for j in range(76)]
        c = [0.,g]
        for j in range(2,77):
            c.append(g*m+math.fsum((a[i-1]-a[i])*c[j-i] for i in range(1,j)))
        return max(abs(c[j]-m*math.sqrt(j)/g) for j in range(1,77))
    def crit(m):
        return math.sqrt(.3/(math.gamma(.5)*1.875))*m
    check(crit(1),'0.30045')
    check(profile(1),'0.24215')
    lines = (here/'pair_rows.tex').read_text().splitlines()
    assert len(lines)==4
    for i,(law,limit,b2) in enumerate([('A',math.exp(.18),'8.60362'),('B',math.pi/4,'7.08404')],1):
        v = raw[f'extended_{law}_24_0_1_0']
        b1,b = float(v['b1']),float(v['b2'])
        check(1e5*b1,'4.97530')
        check(1e5*b,b2)
        m = b/b1-(2-math.sqrt(2))
        assert abs(m-float(v['M']))<1.e-14
        vals = [m,float(v['Z']),crit(m),crit(limit),float(v['Enorm']),profile(m),profile(limit)]
        printed = lines[i].split('\\')[0].strip().split(' & ')
        assert printed==[law]+[f'{x:.5f}' for x in vals],printed
    assert float(raw['extended_A_24_0_1_0']['Enorm'])>6*float(raw['extended_B_24_0_1_0']['Enorm'])
    rows=[raw[f'extended_B_24_{z}_1_0'] for z in (-1,0,1)]
    for r,t in zip(rows,('0.62635','0.24622','0.09894')):
        check(r['Z'],t)
    for key,upper in [('M',6.4e-8),('Enorm',2.3e-9)]:
        x=[float(r[key]) for r in rows]
        assert max(x)-min(x)<upper
    for tag,a,b in [('extended_C_24_0_1_0','1.18735','1.21687'),
                    ('tiny_C_104_0_1_84','1.04303','1.04476'),
                    ('tiny_C_200_0_1_180','1.05206','1.05262')]:
        check(cont[tag]['M'],a)
        check(cont[tag]['MZ'],b)
    r,e=[row for row in read('slopes') if int(row['k'])==24]
    assert r['b1']==e['b1']
    distance=abs(Decimal(e['b2'])-Decimal(r['b2']))
    check(distance*10**14,'2.54603')
    assert distance/2<Decimal('1.274e-14')
    with (here.parent/'graphs'/'graph_results.csv').open(newline='') as f:
        sel=[t for t in csv.DictReader(f) if int(t['k'])==16 and t['law']=='A']
    assert len(sel)==12
    assert all(float(t['proxy_pct'])<float(t['limit_pct']) for t in sel)
    assert [float(t['z']) for t in sel if float(t['proxy_pct'])>=float(t['unit_pct'])]==[-1.]*4
check_paired_table()
print('PASS: paired comparison, three window values, phase samples, network ranking, noise midpoint.')


# Rebuild the two-observable comparison independently from raw trajectory
# records. Evaluate the error profile by a scalar convolution rather than the array
# formula in reproduce.py. At order .7 use affine interpolation in m
# between two solutions of the scalar recurrence.
def verify_joint_comparison():
    import itertools, statistics
    def solution(a,m,n):
        A,G=math.gamma(1+a),math.gamma(2-a)
        w=[(j+1)**(1-a)-j**(1-a) for j in range(n)]
        k=[0.]+[w[j-1]-w[j] for j in range(1,n)]
        c=[0.,G]
        for j in range(2,n+1):
            c.append(G*m+math.fsum(k[i]*c[j-i] for i in range(1,j)))
        return [c[j]-m*j**a/A for j in range(1,n+1)]
    coeff={a:(solution(a,0.,n),solution(a,1.,n)) for a,n in ((.5,76),(.7,3171))}
    def independent(r):
        a=float(r['alpha'])
        z=float(r['z'])
        m=float(r['b2'])/float(r['b1'])-2+2**(1-a)
        C=.3/math.gamma(1-a)
        def root(q):
            return 2*C*q*q/(math.sqrt(z*z+4*1.875*C*q*q)+z)
        def err(q):
            return max(abs((1-q)*x+q*y) for x,y in zip(*coeff[a]))
        return [ratio(root(q),float(r['Z'])) for q in (1.,m)]+[
                ratio(err(q),float(r['Enorm'])) for q in (1.,m)]
    def coord(row):
        return (row['law'],int(row['k']),float(row['z']),float(row['c']))
    dense=set(itertools.product('ABC',[16],[i/4 for i in range(-4,5)],[.25,1.,4.]))
    standard=set(itertools.product('ABC',range(6,25,2),[-1.,0.,1.],[1.]))
    standard.update(itertools.product('D',[8,12,16,20,22,24],[-1.,0.,1.],[1.]))
    assert (len(standard),len(dense),len(standard&dense))==(108,81,9)
    rows=read('comparison')
    assert len(rows)==189
    for lab,expected in [('Primary',standard),('Dense',dense)]:
        assert {coord(t) for t in rows if t['grid']==lab}==expected
    vals={}
    for row in rows:
        r=raw[row['tag']]
        assert coord(r)==coord(row) and float(r['Tf'])==1
        y=independent(r)
        for x,k in zip(y,['amp_unit_pct','amp_two_pct','err_unit_pct','err_two_pct']):
            assert abs(x-float(row[k]))<2e-8,(x,row[k])
        assert int(row['both_lower'])==int(y[1]<y[0] and y[3]<y[2])
        vals[row['tag']]=y
    lines=(here/'comparison_rows.tex').read_text().splitlines()[1:-1]
    assert len(lines)==6
    for line,grid,law,expected in zip(lines, ['Primary']*5+['Dense'],
                    ['A','B','C','ABC','D','ABC'],[26,30,25,81,0,81]):
        parts=line.split('\\')[0].strip().split(' & ')
        sel=[r for r in rows if r['grid']==grid and r['law'] in law]
        assert parts[:3]==[grid,'A--C' if law=='ABC' else law,str(len(sel))]
        assert sum(int(r['both_lower']) for r in sel)==expected
        assert len(parts)==7
        for col,t in enumerate(parts[3:]):
            check(statistics.median(vals[r['tag']][col] for r in sel),t)
    finer=[r for r in rows if r['grid']=='Primary' and int(r['k'])>=12 and r['law']!='D']
    assert len(finer)==63 and all(int(r['both_lower']) for r in finer)
    check(float(raw['extended_A_24_0_1_0']['Enorm'])/float(raw['extended_B_24_0_1_0']['Enorm']),'6.27')
    for v,s in zip(vals['main_C_6_1_1_0'],('11.37','20.38','1.23','27.99')):
        check(v,s)
    same=[]
    for letter,z in itertools.product('ABCD',(-1,0,1)):
        r=raw[f'main_{letter}_8_{z}_1_0']
        d,=[x for x in matched.values() if x['law']==letter and float(x['k'])==8 and float(x['c'])==1 and float(x['z'])==z]
        for key in ('M','Enorm'):
            assert abs(float(r[key])-float(d[key]))<1e-13
        same.append((abs(float(d['Z'])-float(r['Z'])),ratio(float(d['Z']),float(r['Z'])),float(d['Zpct'])))
    assert len(same)==12
    assert max(x[0] for x in same)<2.86e-7 and max(x[1] for x in same)<1.47e-4
    check(min(x[2] for x in same),'1.76')
    check(max(x[2] for x in same),'12.70')
    assert sum(int(cont[r['tag']]['jhat'])==int(r['nstar']) for r in primary)==93
    check(matched['scan_B_6_-1_0.25_0']['Epct'],'25.82')
    print('PASS: primary and dense grid coverage, both observables, medians and 12 paired long-time amplitudes.')
verify_joint_comparison()
