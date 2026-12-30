"""#990. One physical February address versus the signed January bond condition."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_support_balance as balance, dispatch_support_expenses as fees
from .record import ROOT, VERIFY, require, read, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_parent_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*fees.FILES,fees.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_parent.py']))
EPS,E,SEAL,use = fees.EPS,fees.E,fees.SEAL,fees.use
ATOM,BETA = 1./16.,.99


def signature():
    r = read(REG)
    require(r['id']==990 and r['eligible']==64 and r['threshold']==EPS and r['identity']==E
            and r['physical_probability']==ATOM, 'One conditional atom')
    fees.verify(read(fees.PUBLIC))
    return SEAL(fingerprints(FILES))


def budget(q,c,children,slack):
    """Audit all four debt conditions at the original root. No changes to policy."""
    require(c.shape==(4,) and children.shape==(8,4) and min(q,c.min(),children.min())>0.,
            'D January and its positive successors')
    ratios = (c[None,:]/children)**np.array([1.,2.,2.,2.])
    diff = q-BETA*ratios.mean(axis=0)
    full = q-BETA*ATOM*np.repeat(ratios,2,axis=0).sum(axis=0)
    gap = max(float(abs(full-diff).max()),float(abs(diff[[0,1,3]]).max()),
              abs(float(min(slack,diff[2]))),-float(slack),-float(diff[2]))
    require(gap<=EPS,'Original bond equalities and borrowing complementarity')
    lower = c[1:]*np.sqrt(BETA*ATOM/(q+EPS))
    require(np.all(children[:,1:]+E>=lower),'Original individual consumptions')
    return gap


def parents(lab,ed,needed):
    ref,feb = balance.ref,balance.feb
    book = ref.book(lab,ed)
    require(ref.canonical([book[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Exact reference')
    base,root = (lab.parent.parent/d for d in ('交付与存量_20261226','交付与货权_20261227'))
    result = {}
    for d,k,j,t,(x,v),seal,_,key in feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d!='2026-03' or k not in needed:
            continue
        require(ref.canonical(seal)==book[d,k]['inputs']['seal'] and j==2 and
                key['sign']==2*k+1,'January root identity')
        saved = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
                # Rebuild both signed roots and all economic checks, including cash budgets.
                full,checks,gaps = ref.check_one(t,x,v,key)
                require(ref.canonical(checks)==ref.canonical(book[d,k]['checks'])
                        and ref.canonical(gaps)==ref.canonical(book[d,k]['errors'])
                        and abs(full).max()<=EPS, 'Original twin audits and complete chance tree')
                m = t.m
                p = m.p
                require(p.beta==BETA and tuple(p.gamma)==(1.,2.,2.,2.) and
                        np.array_equal(t.prob,np.full(8,.125)) and
                        np.array_equal(m.prob,np.full(16,ATOM)),'Original marginal utilities')
                z,u = [t.allocation(x[h],v[h]) for h in (0,1)]
                q = float(z['bond_price'][0])
                c = z['consumption'][0]
                slack = z['next_bonds'][0]-np.asarray([*p.debt_floors,0.])
                require(min(slack[:2])>0.,'Unconstrained workers and producers')
                err = budget(q,c,u['consumption'],slack[2])
                result[k] = dict(price=q,consumption=c.tolist(),error=err,
                                 buyer_slack=float(slack[2]),original=float(abs(full).max()))
        finally:
            t.s = saved
    require(set(result)==needed,'All retained parents')
    return result


def floor(price,nonworkers,short):
    """A lower bound even if the three January consumption shares can change."""
    require(price>0. and nonworkers>0. and len(short)==3,'Positive prior, three resource bounds')
    composite = nonworkers/np.sqrt(price+EPS)
    minimum = np.sqrt(ATOM*BETA)*composite
    available = -np.asarray(short)+EPS
    upper = np.maximum(available,0.)/np.sqrt(ATOM*BETA)
    distance = minimum-available
    require(np.all(np.diff(distance)>=-E) and
            np.max(abs(distance-(np.sqrt(BETA/(16.*(price+EPS)))*nonworkers-available)))<E,
            'Same conditional limits')
    return dict(lower=float(minimum),available=available.tolist(),upper=upper.tolist(),
                ratio=(upper/composite).tolist(),gap=distance.tolist())


def compute(lab,publish):
    code = signature()
    home = use.prev.home(lab).parent
    accounts = read(home/'expenses989.json')
    require(SEAL(accounts)==read(fees.PUBLIC)['private'] and
            accounts['D'].keys()==accounts['Dwide'].keys(), 'Same surviving addresses')
    ids = [int(i) for i in accounts['D']]
    needed = {i//512 for i in ids}
    roots = parents(lab,'A',needed)
    require(roots==parents(lab,'B',needed),'Both archives, original parents')
    details = dict(parents={str(i):u for i,u in roots.items()})
    summary = {}
    for k in fees.CASES:
        receipts = {}
        for i in ids:
            base = roots[i//512]
            receipts[str(i)] = floor(base['price'],sum(base['consumption'][1:]),
                                     accounts[k][str(i)]['shortfall'])
        details[k] = receipts
        gaps = np.asarray([s['gap'] for s in receipts.values()])
        ratios = np.asarray([s['ratio'] for s in receipts.values()])
        upper = np.asarray([s['upper'] for s in receipts.values()])
        summary[k] = dict(excluded=(gaps>EPS).sum(axis=0).tolist(),minimum=gaps.min(axis=0).tolist(),
                          upper=upper.max(axis=0).tolist(),ratio=ratios.max(axis=0).tolist())
    path = home/'parent990.json'
    if publish and not path.exists():
        write_json(path,details)
    require(signature()==code and read(path)==details,'Individual original addresses')
    out = dict(id=990,code=code,private=SEAL(details),results=summary,n=len(ids),
               january=len(needed),february=len({i//64 for i in ids}),march=len({i//8 for i in ids}),
               bond=max(s['error'] for s in roots.values()),original=max(s['original'] for s in roots.values()))
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==990 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'] and
            0<r['january']<=r['february']<=r['march']<=r['n']==64 and
            min(r['bond'],r['original'])>=0. and max(r['bond'],r['original'])<=EPS,
            'Original root comparison')
    for k in fees.CASES:
        row = r['results'][k]
        a,b,c = row['excluded']
        require(0<=a<=b<=c<=r['n'] and min(np.diff(row['minimum']))>=-E and
                all(min(row[l])>=0. and max(np.diff(row[l]))<=E for l in ('upper','ratio')) and
                all((x>EPS)==(n==64) for x,n in zip(row['minimum'],row['excluded'],strict=True)),
                'Resources, paired consumption and the prior composite')
    return [r['results'][k]['excluded'] for k in fees.CASES]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Both archived parents')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Original checks')
