"""#970. Two-sided E16/E35 support conditional on signed #965 root controls. Read only."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from . import dispatch_timing_continuation as cont
from .record import ROOT, digest, fingerprints, read, require

fixed, old, canonical = cont.fixed, cont.old, cont.tr.canonical
debt, f = fixed.debt, fixed.debt.frac
REG = ROOT/'references/lc_evidence_dispatch_support_bonds_20261230.json'
FILES = (REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_support_bonds.py',
         cont.PUBLIC, fixed.PUBLIC, debt.PUBLIC)
ROWS = [4, 7, 9]
TOL, GUARD, DJ, DB = Q(1,10**8), Q(1,10**12), Q(1,10**11), Q(32,10**12)


def registration():
    r = read(REG)
    require(r['id']==970 and r['requires']==[955,962,965] and r['rows']==ROWS
            and r['case']==read(fixed.REG)['case'] and r['origin']==read(cont.REG)['origin']
            and r['budget']==dict(new_solves=0,new_trees=0,jacobians=0,retries=0)
            and r['bounds']==dict(raw=1.e-8,scaled=1.e-8,guard=1.e-12,investment=1.e-11,
                                  bond_faces=3.2e-11)
            and TOL+GUARD==debt.EPS and float(TOL)==cont.TOL, 'Fixed #970 design')
    return r


def gate():
    """No lab path is touched until the published eight-child receipt passes."""
    registration()
    require(cont.PUBLIC.is_file(), 'Await public #965 receipt')
    r = read(cont.PUBLIC)
    require(cont.verify(r) in ('local_pass','parent_failure') and r['n']==r['passed']==8
            and tuple(p['sign'] for p in r['parent'])==old.SIGNS, 'Require signed #965 8/8')
    return r


def reviews(lab, r):
    root = cont.folder(lab)
    rows = [read(root/f'child{k}'/'review.json') for k in cont.ORDER]
    require(canonical(rows)==r['records'] and cont.verdict(rows)
            and cont.decision(rows,r['parent'])==r['verdict']
            and [a['limit'] for a in rows]==r['limits'] and [a['steps'] for a in rows]==r['steps'],
            'Signed ordered #965 reviews')
    for k,a in zip(cont.ORDER,rows,strict=True):
        p = root/f'child{k}'
        require(a['child']==k and a['code']==r['code'] and a['last']==digest(p/'end.json')
                and tuple(z['sign'] for z in a['checks'])==old.SIGNS
                and sum(z['branches'] for z in a['checks'])==1198368, 'Both signed histories')
    return rows


def controls(lab,rows,x,v,y):
    """Read only arr_0 from each final checkpoint, in physical label order."""
    roots = {}
    for a in rows:
        k,n = a['child'],a['steps']
        p = cont.folder(lab)/f'child{k}'
        start,end = read(p/'start.json'),read(p/'end.json')
        path = p/f'step{n:02d}.json'
        require(start['fixed']==cont.array_sha(x,v,y) and start['opening']==a['opening']
                ==cont.array_sha(y[k:k+1]) and start['experiment']==a['code']
                and start['child']==end['child']==k and end['count']==n
                and end['previous']==digest(path) and end['last']==read(path)['state']
                and end['last']['limit']==a['limit'], 'Frozen inherited state and last step')
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as source:
            h = source['arr_0']
        require(h.shape==(1,32) and h.dtype==np.float64 and np.isfinite(h).all()
                and cont.array_sha(h)==a['control'], 'Signed first decision only')
        roots[k] = h
    return np.vstack([roots[k] for k in range(8)])


def endpoints(lo,hi,W,B,G,cash,bond,face,q):
    """Strict signs only. Both financial functions decrease for nonnegative prices."""
    require(0<lo<=hi and min(W,B,G,q)>0 and 0<=face<B and min(cash,bond)>=0,
            'Positive price and budget domain')
    def low(z):
        return G*max(Q(0),W-cash-(B+face)*z)**2-bond-z
    def high(z):
        return G*max(Q(0),W+cash-(B-face)*z)**2+bond-z
    above,below = low(hi),-high(lo)
    side = 'finance_above' if above>0 else 'finance_below' if below>0 else 'overlap'
    return dict(lo=lo,hi=hi,above=above,below=below,side=side,
                fixed=bool(lo<=q<=hi and low(q)<=0<=high(q)))


def support(A,L,W,B,G,q,slope,pj,beta,*,joint=True,protected=True):
    """L is the producer-weighted mean construction shadow. Inputs are rational."""
    require(min(A,L,pj,beta)>0 and slope>=0,'Positive investment terms')
    guard = GUARD if protected else Q(0)
    cost = TOL*(min(Q(1),pj) if joint else 1)+guard
    bond = TOL*(min(Q(1),beta) if joint else 1)+guard
    radius = cost+(slope*DJ+GUARD if protected else 0)
    return endpoints((A-radius)/L-bond,(A+radius)/L+bond,W,B,G,TOL+guard,bond,
                     DB if protected else Q(0),q)


def decisions(s):
    if s['joint']['side']!='overlap':
        return s['joint']['side']
    if s['unguarded']['side']!='overlap':
        return 'guard_sensitive'
    return 'fixed_price_excluded' if not s['joint']['fixed'] else 'not_excluded'


def packed(s):
    return {k:float(v) if isinstance(v,Q) else v for k,v in s.items()}


def audit(t,ctx,v,w):
    x,z,y = ctx[:3]
    a = t.allocation(y,np.repeat(w,2,axis=0))
    m,p = t.m,t.m.p
    J,q = f(z['j'][0]),f(z['bond_price'][0])
    W,B = -sum(map(f,x[0,11:14])),-sum(map(f,y[0,11:14]))
    require(tuple(p.gamma)==(1,2,2,2) and np.array_equal(m.prob,np.full(16,1/16))
            and J>TOL and np.all(y[:,8]==z['j'][0]) and sum(map(f,x[0,14:16]))==0
            and np.all(y[:,11:14]==z['next_bonds'][0,:3]) and min(m.change,p.chi_j)>=0
            and np.all(a['consumption']>0) and np.all(z['consumption']>0),
            'Original #955 domain and inheritance')
    pj,beta = f(p.pj_bar),f(p.beta)
    slope = f(p.chi_j)+f(m.change)
    A = pj*f(np.exp(x[0,2]))+f(p.congestion)*sum(map(f,x[0,7:9]))+slope*J-f(m.change)*f(x[0,8])
    I,G = [[beta/16/f(c)**2 for c in a['consumption'][:,i]] for i in (1,3)]
    L = list(map(f,a['shadow'][:,2]))
    require(all(len(u)==16 and min(u)>0 and u[::2]==u[1::2] for u in (I,G,L)),
            'Sixteen positive and paired terms')
    C,D = map(f,z['consumption'][0,[1,3]])
    IL = sum(i*l for i,l in zip(I,L,strict=True))
    mean = IL/sum(I)
    raw = [A-C*C*IL,q-C*C*sum(I),q-D*D*sum(G)]
    scaled = [raw[0]/pj,raw[1]/beta,raw[2]/beta]
    require(raw[0]-mean*raw[1]==A-q*mean and abs(W-D-q*B)<GUARD,
            'Eliminate current consumption and verify the common financial budget')
    signed = {}
    for unit,values in zip(fixed.UNITS,(raw,scaled),strict=True):
        actual = t.residual(x,v,w,unit=='scaled')[0]
        require(max(abs(f(actual[j])-u) for j,u in zip(ROWS,values,strict=True))<GUARD,
                'Signed independent formula versus parent residual')
        signed[unit] = actual[ROWS].tolist()
    args = (A,mean,W,B,sum(G),q,slope,pj,beta)
    s = dict(raw=support(*args,joint=False),joint=support(*args),
             unguarded=support(*args,protected=False))
    prior = fixed.debt_gap(t,ctx,a)
    require(float(s['raw']['hi'])==prior['upper'] and
            s['raw']['lo']<=s['joint']['lo']<=s['unguarded']['lo'] and
            s['unguarded']['hi']<=s['joint']['hi']<=s['raw']['hi'],
            'Replicate #955 upper price and nest production intervals')
    return dict(rows=signed,price=float(q),wedge=float(A-q*mean),side=decisions(s),
                tests={k:packed(val) for k,val in s.items()})


def compare(t,x,v,y,pred,w,ref,receipt):
    sign = receipt['sign']
    ctx = fixed.renew._context(t,x,y,v,sign)
    before = audit(t,ctx,v,pred)
    after = audit(t,ctx,v,w)
    require(before['tests']['joint']['fixed'] and before['side']=='not_excluded'
            and before['price']==after['price'],'#962 signed positive control')
    delta = {}
    for unit in fixed.UNITS:
        start,end = before['rows'][unit],after['rows'][unit]
        require(start==[ref['rows'][unit][j] for j in ROWS] and abs(end[0])==receipt[unit]['E16']
                and end[1:]==[receipt[unit]['bonds'][j-6] for j in ROWS[1:]],
                'Original signed rows at both endpoints')
        delta[unit] = np.subtract(end,start).tolist()
    return dict(predicted=before,conditional=after,delta=delta)


def replay(lab):
    r = gate()
    rows = reviews(lab,r)
    summaries = []
    for ed in 'AB':
        with cont.case(lab,ed) as (t,x,_,_,v,pred,y):
            w = controls(lab,rows,x,v,y)
            require(cont.parent(t,x,v,w,rows)==r['parent'],'Exact #965 parent readback')
            for receipt in r['parent']:
                ref = read(fixed.folder(lab)/f"{ed}{receipt['sign']}.json")['final']
                summaries.append(compare(t,x,v,y,pred,w,ref,receipt))
    require(len(summaries)==4 and all(d==summaries[0] for d in summaries)
            and gate()==r,'Two archives and both collateral signs agree')
    body = dict(id=970,code=canonical(fingerprints(FILES)),source=r['sha'],checks=4,
                new_solves=0,parent=r['verdict'],**summaries[0])
    return dict(body,sha=canonical(body))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=Path,required=True)
    print(json.dumps(replay(parser.parse_args().lab),indent=2,allow_nan=False))

