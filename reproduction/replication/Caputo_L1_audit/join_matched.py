"""Join both batches of long L1 paths. Validate independent terminal and short-time data."""
from pathlib import Path
from itertools import product
import math,csv
from collections import defaultdict
D=Path(__file__).resolve().parent/'data'
def read(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def eq(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-11),(x,y)
def ident(r):return r['law'],int(r['k']),float(r['z']),float(r.get('c','1'))
def run(write=False):
    origin=[r for r in read('paired') if r['group']=='diagonal']+read('matched_short')
    same={ident(x):x for x in origin}
    old={ident(x):x for x in read('../disc/long')}
    extra={ident(x):x for x in read('matched_long')}
    diag={r['tag']:r for r in read('../disc/diagonal_check')}
    checkpoint=defaultdict(dict)
    for r in read('../disc/checkpoints')+read('matched_checkpoints'):
        tag=r['tag'] if 'tag' in r else same[ident(r)]['tag']
        i=int(r['n']);assert i not in checkpoint[tag];checkpoint[tag][i]=r
    nodes={(x['tag'],int(x['n'])):x for x in read('nodes')+read('matched_nodes')}
    design=set(product('ABCD',range(4,9),(-1,0,1),[1])) | set(product('ABCD',[6],[j/4 for j in range(-4,5)],[.25,1,4]))
    assert len(origin)==len(design)==156 and not old.keys()&extra.keys()
    assert set(same)==design==old.keys()|extra.keys()
    assert set(checkpoint)=={r['tag'] for r in origin}
    raw=[]; mx=0
    for l,k,z,c in sorted(same):
        key=l,k,z,c; r=same[key];tag=r['tag']; s=old.get(key,extra.get(key));dx=diag.get(tag,s)
        Y=float(dx['Z_discrete']);Z=float(r['Z']);a=float(r['alpha']);K=1.875;C=.3/math.gamma(1-a)
        h=2.**-k;t=c/h**2; n=int(t/h)
        assert n==int(s['Nlong']) and float(r['T'])==t
        m=float(s['b2'])/float(s['b1'])-2+2**(1-a)
        eq(m,s['M']);eq(m,r['M']);eq(Y,s.get('Z',s.get('Z_discrete')))
        eq((.5*float(s['I1'])+float(s['I2']))*t**(a/2),Y)
        eq(float(r['Zhat']),s.get('Zpred',s.get('Zhat')))
        eq(float(dx['Z_continuous']),Z)
        ck=checkpoint[tag]
        assert set(ck)==set(range(1,2**k+1))|{2**j for j in range(k+1,int(math.log2(n))+1)}
        for i,q in ck.items():
            x=[]
            for name,base in zip(('I1','I2','R1','R2','B1','B2'),(.4,.1,0,0,0,0)):
                u=float(q['U_'+name]);x.append(base+u*h**a)
                if (tag,i) in nodes:
                    delta=abs(u-float(nodes[tag,i]['disc_'+name]))
                    assert delta<1e-10;mx=max(mx,delta)
                if i==n:eq(s[name],x[-1])
            assert min(*x,1-x[0]-x[2],1-x[1]-x[3])>=-1e-12
            if i<=2:eq(.5*sum(x[-2:]),s['b'+str(i)])
        rad=(K*Y**2+z*Y)/C;eq(rad,s['radicand'])
        E=float(r['Enorm']);s1=dx['EfromZ_disc'];assert (rad>0)==bool(s1)
        if s1:
            eq(s['MZ'],math.sqrt(rad));eq(dx['EfromZ_disc_rel'],abs(float(s1)-E)/E)
        assert 0<float(s['qmin'])<float(s['qmax'])<1 and float(s['min_state'])>=0 and float(s['max_B'])<=1.4
        res=max(float(s[t]) for t in ('direct_Tf','direct_half','direct_T'));eq(res,s['max_direct_residual'])
        dg=abs(Y-float(s['Z_finer']));assert res<1e-10 and dg<1e-9
        raw.append(dict(tag=tag,law=l,k=k,z=z,c=c,h=h,T=t,Nlong=n,alpha=a,lam=r['lambda_double'],M=r['M'],Z_disc=Y,Z_cont=Z,
          Zpred=r['Zhat'],Zpred_rel=abs(float(r['Zhat'])-Y)/Y,Zdiff=abs(Y-Z),direction=s.get('direction',s.get('dir_max')),
          Enorm=E,nstar=r['nstar'],Ehat=r['Ehat'],Ehat_rel=r['Ehat_rel'],radicand=rad,inverse_valid=int(rad>0),
          EfromZ_disc=s1,EfromZ_disc_rel=dx['EfromZ_disc_rel'],Z_refine_delta=dg,max_direct_residual=res))
    if write:save('same_step',raw)
    else:
        got=read('same_step');assert len(got)==len(raw)
        for x,y in zip(raw,got):
            for key,v in x.items():
                if key in ('tag','law') or v=='':assert y[key]==v
                else:eq(y[key],v)
    print('Full L1',len(raw),'cases',sum(r['Nlong'] for r in raw),'steps',sum(map(len,checkpoint.values())),'checkpoints, max common scaled state difference',mx)
    print('nonpositive radicands',[r['tag'] for r in raw if not r['inverse_valid']])
if __name__=='__main__':run(True)
