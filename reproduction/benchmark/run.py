"""Reconstruct all benchmark data from the packaged trajectories. See README.md."""
import argparse,csv,sys,math,statistics
from itertools import product
from pathlib import Path
from math import gamma,log,exp,sqrt,pi,sin
from methods import np,digamma,weight,ln2,brentq,J,profile,factors,first2,root

here=Path(__file__).resolve().parent
base=here.parent

def read(f):
    with f.open(newline='') as stream: return list(csv.DictReader(stream))

def write(name,rows):
    filename=here/(name+'.csv')
    if options.write:
        with filename.open('w',newline='') as stream:
            out=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
    else:
        ref=read(filename)
        assert len(ref)==len(rows)
        for i,(row,saved) in enumerate(zip(rows,ref),2):
            assert row.keys()==saved.keys()
            for key,val in row.items():
                old=saved[key]
                if old==str(val):continue
                assert math.isclose(float(old),float(val),abs_tol=1.e-8,rel_tol=1.e-8),(name,i,key,old,val)
    print('Wrote' if options.write else 'Matched',name,len(rows),flush=True)

def net(d):
    # Separate direct matrix solves for the first S,I,R state.
    if d==2:
        W=np.array([[0,2.],[.5,0]])
        I=np.array([.4,.1]); Q=np.ones(2)
        K,v,init,rho=1.875,.75,.3,1.
    else:
        W=np.loadtxt(base/'graphs'/f'W{d}.csv',delimiter=',')
        N=[r for r in read(base/'graphs/nodes.csv') if int(r['d'])==d]
        I,Q=[np.array([float(r[t]) for r in N]) for t in ('I0','Q')]
        rec=next(r for r in read(base/'graphs/constants.csv') if int(r['d'])==d)
        K,v,init,rho=[float(rec[k]) for k in ('K','b_v','initial_projection','rho')]
    G=.6*np.eye(d)+.4*W
    u=Q*(W@I)/((1+.2*(W@I))*rho)
    def update(a,L,lam):
        D=gamma(2-a)*exp(-a*L)
        M=np.zeros((d,3,3))
        M[:,0,0]=1+D*u*lam;M[:,0,2]=-D
        M[:,1,0]=-D*u*lam; M[:,1,1]=1+D; M[:,2,1]=-D; M[:,2,2]=1+D
        rhs=np.stack([1-I,I,np.zeros_like(I)],axis=1)
        I1=np.linalg.solve(M,rhs[:,:,None])[:,1,0]
        return float((G@I1).mean())
    return K,v,init,float((G@I).mean()),update

def truth(l,b):
    r=log(2/b)
    return {'A':.5-.09/r,'B':.5-.5*log(pi/4)/r,
            'C':.5+(-.065+.05*sin(2*log(r)))/r,
            'D':.7+.4*b/(1+2*b),'R':.7+.24*.12/(.12+b)}[l]

def collect():
    obs=read(base/'refinement/measurements.csv')
    for r in obs:
        g=r['group']
        if g in ('main','extended'):
            yield 'primary',2,r
            if int(r['k'])==16 and r['law']!='D':yield 'dense',2,r
        else:yield ('dense' if g=='window' else g),2,r
    for r in read(base/'refinement/prefix.csv'):yield 'prefix',2,r
    for r in read(base/'joint/joint.csv'):yield 'joint',16,r
    for r in read(base/'graphs/graph_results.csv'):yield 'graphs',int(r['d']),r

def observations():
    network={d:net(d) for d in [2,16,120]}
    records=[]; diagnostics=[]; primary=[]; gaps={}
    for group,d,r in collect():
        graph=group=='graphs'
        a={'D':.7,'R':.94}.get(r['law'],.5)
        k=int(r['k'])//2 if graph else int(r['k'])
        L=k*ln2
        b,c,z,Z=[float(r[key]) for key in ('b1','b2','z','Z')]
        E=float(r['E']) if not graph else ''
        scale=float(r.get('c',1))
        lam=1-z*exp(-a*(L+.5*log(scale)))
        tau=r.get('tau','')
        tag=r.get('tag',f"{group}_{d}_{r['law']}_{k}_{z}_{tau}")
        K,bv,init,j0,first=network[d]
        C=init/gamma(1-a)
        j=first(a,L,lam)
        h=exp(-L)
        assert abs(b/(j0*gamma(2-a)*exp(-a*L))*(1+gamma(2-a)*exp(-a*L))-1)<2e-12
        if not graph:
            assert abs(j-float(r.get('j1',r.get('j1_recovered'))))<3e-14
        m,eta,bd=factors(a,L,b,c,j)
        assert abs(m['ratio']-float(r.get('M',r.get('M_h'))))<2.e-12
        t=truth(r['law'],b)
        exact=exp((a-t)*L)
        assert abs(m['inv']-exact)<5.e-13
        r0,r1=(j-2*c)/b,(b+h*(j-c)-c)/b
        assert r0>0>r1
        rid=dict(tag=tag,group=group,law=r['law'],k=k,z=z,c=scale,d=d,tau=tau)
        diagnostics.append(dict(**rid,R0=r0,R1=r1,eta=eta,bound=bd,actual=abs(m['one']-m['inv'])))
        if group=='primary' and r['law'] in 'ABC':
            primary.append((rid,b,c,j,L,m,lam,Z,E))
        if not graph:
            P=profile(a,J(a))
            assert P.n=={.5:76,.7:3171}[a]
        for method,y in m.items():
            if graph:
                zpred=(sqrt(z*z+4*K*C*y*y)-z)/(2*K)
                zcor=zpred-log(y)/L*C*y*y/(2*K*zpred+z)*(digamma(1-a)-2/a*log(bv*zpred/(gamma(2-a)*j0)))
                epred=pj=ecor=pc=''
            else:
                args=(L,z,K,C,bv,j0,y)
                zpred,epred,pj=P.predict(*args)
                zcor,ecor,pc=P.predict(*args,'fft') if r['law']!='C' else ('','','')
                if r['law']!='C':
                    direct=P.signed(y,-log(y)/L,'direct')
                    fast=P.signed(y,-log(y)/L)
                    gap=np.max(abs(direct-fast))
                    assert gap<3e-12
                    old=gaps.setdefault(P.n,[0,0.,0.,0])
                    old[0]+=1
                    old[1]=max(old[1],gap)
                    old[2]=max(old[2],abs(abs(direct).max()-ecor))
                    old[3]+=int(abs(direct).argmax()+1!=pc)
                if method in ('ratio','inv') and d==2:
                    assert max(abs(zpred-float(r[method+'Z'])),abs(epred-float(r[method+'E'])))<1e-9
                    if method=='inv' and r['law'] in 'AB':
                        assert max(abs(zcor-float(r['corZ'])),abs(ecor-float(r['corE'])))<5e-11
            pct=lambda u,v:100*abs(u/v-1) if u!='' else ''
            records.append(dict(**rid,method=method,m=y,dM=abs(y-exact),dq=abs(a-log(y)/L-t),
                          Z=zpred,E=epred,Zpct=pct(zpred,Z),Epct=pct(epred,E),j=pj,
                          Zcorr=zcor,Ecorr=ecor,Zcorrpct=pct(zcor,Z),Ecorrpct=pct(ecor,E),jcorr=pc))
    assert len(primary)==90
    for n,rec in gaps.items():print('Signed checks J, count, worst entry, worst maximum, index mismatches',n,*rec)
    write('fft_check',[dict(J=n,checks=t[0],signedMax=t[1],maximumMax=t[2],differentIndex=t[3]) for n,t in gaps.items()])
    write('results',records)
    write('diagnostics',diagnostics)
    return records,primary

def summarize(records):
    summaries=[];wins=[]
    def groups():
        for g,laws in [('primary','ABC AB A B C D'),('matched','ABC AB D'),('dense','ABC AB'),
                       ('joint','ABC AB A B C'),('graphs','A R'),('prefix','AB A B')]:
            for laws0 in laws.split():
                rows=[r for r in records if r['group']==g and r['law'] in laws0]
                yield g,laws0,'all',rows
                if laws0 in ('ABC','AB') or g in ('graphs','prefix'):
                    for key in ('k','z'):
                        levels=sorted(set(r[key] for r in rows))
                        if len(levels)==1:continue
                        for v in levels:yield g,laws0,key+f'{v:g}',[r for r in rows if r[key]==v]
    for g,laws,subset,S in groups():
        rows={m:[r for r in S if r['method']==m] for m in ('ratio','inv','one','zero','deb')}
        for m,R in rows.items():
            assert R
            row=dict(group=g,laws=laws,subset=subset,method=m,n=len(R))
            for f in ('dM','dq','Zpct','Epct','Zcorrpct','Ecorrpct'):
                vals=[r[f] for r in R]
                row[f]=statistics.median(vals) if '' not in vals else ''
                row[f+'Max']=max(vals) if '' not in vals else ''
            summaries.append(row)
            if subset not in ('all','z-1','z0','z1') or g=='graphs':continue
            for ref,correct,corrref in dict.fromkeys([('ratio',0,0),('inv',0,0),(m,1,0),('inv',1,1),('ratio',1,0)]):
                if (m==ref and correct==corrref) or (correct and 'C' in laws):continue
                a,b=('corr' if v else '' for v in (correct,corrref))
                take=[]
                for x,y in zip(R,rows[ref]):
                    assert x['tag']==y['tag']
                    take.append([x[f+a+'pct']<y[f+b+'pct'] for f in 'ZE'])
                wins.append(dict(group=g,laws=laws,subset=subset,candidate=m+a,baseline=ref+b,n=len(R),
                                 Z=sum(t[0] for t in take),E=sum(t[1] for t in take),both=sum(all(t) for t in take)))
    assert len(wins)==len({tuple(r.values()) for r in wins})
    write('summary',summaries);write('wins',wins)

def noise(primary):
    records=[];checks=[];summary=[]
    def recover(y,L):
        return brentq(lambda u:.23/(1+exp(u*L)/gamma(2-u))-y,.2,.9,xtol=1.e-15)
    def evaluate(y,L,z,aa,correct,n=76):
        # Output in the same units as the unperturbed run, taking T=h^(-2).
        t=exp((aa-.5)*L)
        p=profile(aa,n)
        args=(L,z*t,1.875,.3/gamma(1-aa),.75,.23,y)
        Z,E,_=p.predict(*args)
        if correct:
            U,V,_=p.predict(*args,'fft')
            return np.array([Z,E,U,V])/t
        return np.array([Z,E])/t
    old=read(base/'refinement/noise.csv')
    old={(r['tag'],r['order'],r['p'],int(r['e']),int(r['f'])):r for r in old}
    validated=0
    for rid,b,c,j,L,clean,lam,Z,E in primary:
        x=exp(-.5*L);h=x*x
        cor=rid['law'] in 'AB'
        basevals={k:evaluate(y,L,rid['z'],.5,cor) for k,y in clean.items()}
        for mode,scale,e,f in product(['known','estimated'],['0.75','0.5','log2'],[-1,1],[-1,1]):
            eps=.01*(x/L**2 if scale=='log2' else exp(-float(scale)*L))
            B=b+eps*e; C=c+eps*f
            loB=B-eps; hiB=B+eps; loC=C-eps; hiC=C+eps
            if mode=='known':
                a=loA=hiA=.5
            else:
                a,loA,hiA=[recover(u,L) for u in (B,hiB,loB)]
            jj=first2(a,L,lam)
            # j1 increases with a here (see the derivative argument in the manuscript).
            loJ=first2(loA,L,lam); hiJ=first2(hiA,L,lam)
            assert .87*.2*lam/1.04<.23 and loJ-2e-15<=j<=hiJ+2e-15
            R0=(loJ-2*hiC)/B
            R1=(hiB+h*(hiJ-loC)-loC)/B
            assert R0>0>R1 and loB>0 and loJ>hiC
            m,eta,bd=factors(a,L,B,C,jj,rad=.7)
            # Enclose M and q0 on the *whole* observation box around the noisy pair.
            Mlo=loC/hiB-weight(hiA); Mhi=hiC/loB-weight(loA)
            assert 0<Mlo<=Mhi
            qlo=loA-log(Mhi)/L; qhi=hiA-log(Mlo)/L
            assert 0<qlo<qhi<1
            q0=a-log(m['ratio'])/L
            r=max(q0-qlo,qhi-q0)*max(abs(digamma(2-qlo)),abs(digamma(2-qhi)))
            gl=gamma(2-q0)*exp(-r); gu=gamma(2-q0)*exp(r)
            Nlo=loC-hiB*weight(qhi);Nhi=hiC-loB*weight(qlo)
            Dlo=exp(-hiA*L)*(loJ-hiC)*gl; Dhi=exp(-loA*L)*(hiJ-loC)*gu
            assert Nlo>0 and Dlo>0
            vlo=Nlo/Dhi; vhi=Nhi/Dlo
            assert vlo-1e-12<=clean['one']<=vhi+1e-12
            assert vlo-1e-12<=m['one']<=vhi+1e-12
            db=max(m['one']-vlo,vhi-m['one'])
            assert abs(m['one']-clean['one'])<=db+1e-12
            if scale!='log2':
                prev=old[rid['tag'],mode,scale,e,f]
                assert abs(float(prev['dM'])-abs(m['ratio']-clean['ratio']))<2e-10
                assert abs(float(prev['dInv'])-abs(m['inv']-clean['inv']))<2e-10
                validated+=1
            noiseid=dict(tag=rid['tag'],law=rid['law'],k=rid['k'],z=rid['z'],
                         order=mode,scale=scale,e=e,f=f)
            discrepancy=0.
            for method,y in m.items():
                est=evaluate(y,L,rid['z'],a,cor)
                offset=abs(est-basevals[method])
                if J(a)>76:
                    alt=evaluate(y,L,rid['z'],a,cor,J(a))
                    discrepancy=max(discrepancy,np.max(abs(alt-est)))
                records.append(dict(**noiseid,method=method,dm=abs(y-clean[method]),
                               dq=abs(a-.5-log(y/clean[method])/L),
                               dZ=offset[0],dE=offset[1],dZcorr=offset[2] if cor else '',
                               dEcorr=offset[3] if cor else '',
                               Zcorrpct=100*abs(est[2]/Z-1) if cor else '',
                               Ecorrpct=100*abs(est[3]/E-1) if cor else ''))
            checks.append(dict(**noiseid,eps=eps,a=a,J=J(a),largerJgap=discrepancy,
                         R0=R0,R1=R1,Mlo=Mlo,Mhi=Mhi,qlo=qlo,qhi=qhi,vlo=vlo,vhi=vhi,
                         vbound=db,eta=eta,bound=bd))
    assert len(checks)==2160 and validated==1440
    print('Noise sign cases',len(checks),'old cases validated',validated,'J range',
          min(r['J'] for r in checks),max(r['J'] for r in checks),'max extension effect',
          max(r['largerJgap'] for r in checks),'eta max',max(r['eta'] for r in checks))
    for mode,scale in product(['known','estimated'],['0.75','0.5','log2']):
        rows=[r for r in records if r['order']==mode and r['scale']==scale]
        for k in sorted(set(r['k'] for r in rows)):
            for method in clean:
                R=[r for r in rows if r['method']==method and r['k']==k]
                assert len(R)==36 and sum(r['law'] in 'AB' for r in R)==24
                data=dict(order=mode,scale=scale,k=k,method=method)
                for key in ('dm','dq','dZ','dE','dZcorr','dEcorr','Zcorrpct','Ecorrpct'):
                    vals=[r[key] for r in R if r[key]!='']
                    data[key+'Max']=max(vals)
                    data[key+'Med']=statistics.median(vals)
                summary.append(data)
    write('perturbations',records);write('boxes',checks);write('noise_summary',summary)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Keep assertions enabled.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    options=parser.parse_args()
    data,primary=observations()
    summarize(data)
    noise(primary)
