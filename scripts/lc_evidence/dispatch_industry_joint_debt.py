"""#884. Connect worker income and pricing to sellers' controls at #801 points."""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_industry_payoff_span as support, dispatch_industry_worker as worker,
               dispatch_industry_mass_lp as lp)
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_joint_debt_20261229.json'
PUBLIC = VERIFY/REG.name
wd = support.wd
T = 1.e-8
# Outward protection for reconstruction and floating point endpoint inversion.
# A retained certificate near a boundary is never a solution.
GUARD = 1.e-11
FILES = list(dict.fromkeys([*support.FILES,support.PUBLIC,*worker.FILES,*lp.FILES,REG,
                            ROOT/'tests/test_lc_dispatch_industry_mass_lp.py',Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_joint_debt.py']))


def signature():
    require(read(REG)['id']==884,'Same debt screen')
    return support.spot.c.issue.basis.canonical(fingerprints(FILES))


def positive_range(lo,hi,a,b):
    """Restrict [lo,hi] by a*x <= b. Empty if lo>hi."""
    if a==0:
        return (lo,hi) if b>=0 else (1.,0.)
    y = b/a
    return (lo,min(hi,y)) if a>0 else (max(lo,y),hi)


def budget_interval(q,eps,floors,income,old=None):
    # The financier has nonnegative next face at interior collateral,
    # the other two agents cannot take unlimited debt. Same at entry.
    left,i,d = floors
    right = -i-d+3*T
    left -= T
    require(left<=right and q>eps,'Positive near bond price and nonempty debt space')
    a,b = (left,right) if old is None else (old,old)
    lo,hi = positive_range(q-eps,q+eps,left,b+income+T+GUARD)
    return positive_range(lo,hi,-right,-a-income+T+GUARD)


def equations(c,y):
    """Holding, plan, and margin rows with the same unnormalized producer mass."""
    r,s,z = c['r'],c['s'],c['b']['z']
    P,f,Q,I,H = (c[k]@y for k in ('P','f','Q','I','H'))
    m = r['prob2'][s,:,None]*r['M2'][s,:,1:]
    owner = m[:,0]
    U = r['u']*np.maximum(c['urgent']@y,0.)
    A = (P[0]-r['share']*U[0]+r['storage_linear']+r['storage_quadratic']*I[0]
         +r['k_stock']*(I[0]-r['free_prev1'][s]))
    G = r['loss']*(P[1:]+(1.-r['share'])*U[1:])+r['k_stock']*(I[1:]-I[0])
    A = float(A)
    C = H[1]-Q[1:]
    direct = wd.profile.p.core.direct.replay(z,s,P[0],P[1:],f[0],f[1:],I[0],I[1:])
    require(I[0]>T*max(1.,z['qref']) and abs(A-owner@G-direct['g'])<GUARD
            and abs(C@owner)<GUARD and min(m.min(),A)>0.,'Positive inventory and archived plan')
    hold = T*min(1.,z['pref'],1./I[0])
    plan = T*min(1.,z['qref'])
    rows = np.stack([G,-G,C,-C,P[1:]-y[23]-T])
    b = np.array([A+hold,-A+hold,plan,plan,0.])+GUARD
    require(np.max(rows@owner-b)<=0. and abs(m[:,2]@(P[1:]-y[23]))<=T*m[:,2].sum()+GUARD,
            'Original #801 investor and owner')
    return rows,b,m


def fixed_mu(q,eps,mu):
    return abs(q-mu)<=2*eps


def proportional(low,high,pi,a,b):
    for x,y in zip(a@pi,b,strict=True):
        low,high = positive_range(low,high,x,y)
    return bool(low<=high)


def setup(c):
    r,s = c['r'],c['s']
    ref = worker.baseline(c)
    income = ref['wage'][0]*ref['labor'][0]-ref['cw'][0]
    bond = r['bond1'][s]
    old = r['old_bonds1'][s]
    future = r['next_bonds1'][s]
    err = max(ref['peak'],abs(old[0]+income-bond*future[0]),abs(old.sum()),abs(future.sum()))
    require(err<=T and min(old[-1],future[-1])>=0. and
            np.min(old[:3]-r['debt_floors'])>=-T and np.min(future[:3]-r['debt_floors'])>=-T,
            'D income, debt signs and budgets')
    return float(err)


def test(c,y):
    r,s = c['r'],c['s']
    w = worker.measure(c,y)
    old = r['old_bonds1'][s,0]
    audit = wd.profile.p.audit.replay(r,s,*(c[k]@y for k in ('Q','f','P','I','H')))
    err = max(float(np.max(abs(audit[k]-w[v]))) for k,v in
              [('worker','cw'),('wage','wage'),('output','output')])
    require(err<GUARD and audit['tight'].min()>=-T,'Independent worker and resource reconstruction')
    q = w['qW']
    eps = T*min(1.,r['beta'])+GUARD
    income = w['wage'][0]*w['labor'][0]-w['cw'][0]
    a,b = budget_interval(q,eps,r['debt_floors'],income)
    d,e = budget_interval(q,eps,r['debt_floors'],income,old)
    rows,rhs,m = equations(c,y)
    mu = m.sum(0)
    low,high = q-2*eps,q+2*eps
    require(low>0.,'Positive worker valuation')
    scaled = proportional(low,high,m[:,0]/mu[0],rows,rhs)
    proof = lp.certify(low,high,rows,rhs)
    status = proof['status']
    require(status in ('kept','excluded','unresolved'),'Conclusive or expressly unresolved')
    if status=='kept':
        x = np.array(proof['m'])
        require(max(low-x.sum(),x.sum()-high,-x.min(),(rows@x-rhs).max())<GUARD,
                'Replay relaxed mass point')
    if status=='excluded':
        v = np.asarray(proof['dual'])
        margin = np.min(v@rows)
        margin = min(low*margin,high*margin)-v@rhs
        require(v.min()>=0. and abs(v.sum()-1.)<=GUARD and margin>-GUARD,'Replay dual')
        if margin<=GUARD:
            status = 'unresolved'
    fixed_i,fixed_f = (fixed_mu(q,eps,mu[k]) for k in (0,2))
    same_price = max(q-eps,mu[0]-eps,mu[2]-eps)<=min(q+eps,mu[0]+eps,mu[2]+eps)
    require((not fixed_i or scaled) and (not scaled or status!='excluded'),
            'Original, proportional, and free sets nested')
    flags = dict(budget_range=a<=b,budget_known=d<=e,owner=fixed_i,finance=fixed_f,both=same_price,
                 buyer_one_sided=q+eps>=mu[1]-eps,scaled=scaled,free=status=='kept',
                 excluded=status=='excluded',ambiguous=status=='unresolved',
                 combined=(status!='excluded' and d<=e and min(e,mu[2]+eps)>=max(d,mu[2]-eps,mu[1]-eps)),
                 variable=(status!='excluded' and a<=b),inherited=(status!='excluded' and d<=e))
    return dict(flags={k:bool(v) for k,v in flags.items()},proof=proof,status=status,worker_error=err,
                wedge=float(q-mu[0]),certificate=[low,high,rows.tolist(),rhs.tolist()])


def folder(lab):
    require(lab.is_absolute() and not lab.resolve().is_relative_to(ROOT),'Private folder')
    return lab/'夜间_20261229'/'共同债价884'


def load(lab,ed):
    points = {k:r for k,r in wd._records(lab).items() if r[1]}
    old = support.roll.old.home(lab)/f'bounds{ed}.json'
    new = support.book.home(lab)/f'detail{ed}.json'
    require(digest(old)==read(support.roll.PUBLIC)['details'] and
            digest(new)==read(support.PUBLIC)['details'],'Exact historical valuations')
    early = {m:{(v['day'],v['i'],v['s'],v['t']):v['fixed'] for v in data if v['fixed']}
             for m,data in read(old).items()}
    late = {m:{tuple(v['address']):v['points'] for v in data if v['points']}
            for m,data in read(new).items()}
    require(len(points)==2160 and all(early[m].keys()==late[m].keys()==points.keys()
                                     for m in support.roll.MARKS),'Exact cohort')
    return points,early,late


def stats(rows):
    flags = tuple(rows[0]['flags'])
    def count(z):
        require(z,'Nonempty subset')
        addresses = {r['address'] for r in z}
        return dict(n=len(z),addresses=len(addresses),windows=len({i[0] for i in addresses}),
                    **{k:sum(r['flags'][k] for r in z) for k in flags},
                    outer_addresses=len({r['address'] for r in z if r['flags']['variable']}),
                    outer_windows=len({r['address'][0] for r in z if r['flags']['variable']}))
    out = {'all':count(rows)}
    for name in ('old_close','old_settle','free_close','free_settle','build','stress'):
        out[name] = count([r for r in rows if r['marks'][name]])
    return out


def compute(lab,ed):
    code = signature()
    points,early,late = load(lab,ed)
    keys = {'_'.join(map(str,k)) for k in points}
    used = set()
    checks = {}
    records = []
    for name,c in wd.stability.contexts(lab,ed,keys):
        addr = wd._address(name)
        require(name not in used,'Unique address')
        used.add(name)
        if addr[:3] not in checks:
            checks[addr[:3]] = setup(c)
        labels,ys = points[addr]
        for j,(stage,y) in enumerate(zip(labels,ys,strict=True)):
            marks = dict(build=bool(c['b']['truth'][0,2]>1.e-10),stress=addr[0]=='2025-12')
            for m in support.roll.MARKS:
                require(len(early[m][addr])==len(late[m][addr])==len(ys),'Same points')
                marks['old_'+m] = early[m][addr][j]['joint']
                marks['free_'+m] = late[m][addr][j][1]
            records.append(dict(address=addr,stage=stage,marks=marks,**test(c,y)))
    require(keys==used and len(records)==3832,'Full evaluations')
    path = folder(lab)/f'proof{ed}.json'
    support.book.save(path,records)
    require(code==signature(),'No source drift')
    w = np.abs([r['wedge'] for r in records])
    rejected = [r['proof']['lower'] for r in records if r['status']=='excluded']
    return dict(id=884,code=code,detail=digest(path),workers=len(checks),original=max(checks.values()),
                labor=max(z['worker_error'] for z in records),
                discrepancy=[float(v) for v in (min(w),np.median(w),max(w))],
                dual_floor=min(rejected,default=None),sets=stats(records))


def verify(body):
    r = body['sets']
    require(body['id']==884 and body['code']==signature() and len(bytes.fromhex(body['detail']))==32
            and body['original']<=T and body['labor']<GUARD,'Certified joint pricing checks')
    require(r['all']['n']==3832 and r['all']['addresses']==2160 and r['all']['windows']==9 and
            [r[k]['n'] for k in ('old_close','old_settle','free_close','free_settle','build')]
            ==[16,32,1135,1101,1051],'Fixed-point and archive nesting')
    for q in r.values():
        require(q['n']==q['free']+q['excluded']+q['ambiguous']
                and q['both']<=min(q['finance'],q['owner'])
                and 0<=q['owner']<=q['scaled']<=q['n']-q['excluded']
                and 0<=q['inherited']<=q['variable']<=q['n']
                and q['budget_known']<=q['budget_range']<=q['n']
                and q['outer_windows']<=q['outer_addresses']<=q['addresses'],'Debt population')
    return r['all']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'A and B')
    if a.lab:
        r = compute(a.lab,a.edition)
        print(verify(r))
        support.book.save(folder(a.lab)/f'report{a.edition}.json',r)
        if a.edition=='B':
            require(r==read(folder(a.lab)/'reportA.json'),'Exact A and B')
            if a.publish:
                support.book.save(PUBLIC,r)
    else:
        print(verify(read(PUBLIC)))
