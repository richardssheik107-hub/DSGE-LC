"""#993. Are unconstrained flexible receipts enough at the original January prices?"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import dispatch_support_balance as ledger, dispatch_support_intersection as last
from .record import ROOT, VERIFY, require, read, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_release_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*last.FILES,last.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_release.py']))
EPS,E,B,SEAL = last.EPS,last.E,last.B,last.SEAL
quotes,fees = last.prior,last.prior.fees
A = ledger.lp.A
MARKETS = ('spot',*quotes.MARKS)
MODES = ('immediate',*fees.cap.RATES)
COSTS = ('workers','materials','prior_bond')


def signature():
    r = read(REG)
    require(r['id']==993 and r['prefixes']==64 and tuple(r['trees'])==ledger.feb.TREE and
            tuple(r['markets'])==MARKETS and tuple(r['tests'])==MODES and tuple(r['steps'])==COSTS and
            (r['threshold'],r['identity'],r['band'])==(EPS,E,B) and A==.99 and
            r['stock']==list(ledger.feb.LABELS),'Both sources and fixed tests')
    last.verify(read(last.PUBLIC))
    return SEAL(fingerprints(FILES))


def receipts(row,band):
    """Exact February limits in January Q units. Each child keeps the inherited stocks."""
    q,s,s0,x,f,i0,w0,w,r,batch,_ = row
    require(abs(q+A*s0-x-f-s)<E and abs(A*i0+q-batch-f-(s-w-r))<E,
            'Original total and unencumbered balances')
    (ql,sl),(qh,sh) = band*np.array([1.,s0])
    require(0.<ql<=qh and 0.<sl<=sh and min(x-w,w,r,batch)>0.,'Units and contracts')
    paid = min(2.*w,sh-r)
    held = max(0.,sl-r-paid)
    pick = x+w-paid
    avail = A*i0+qh-batch-held
    outer = A*s0+qh-sl-(x-w)
    require(qh>=batch and paid>=0. and avail>0. and outer+E>=avail and pick+E>=x-w,
            'Feasible original reserve, positive receipts')
    # Independent LP variables: output, total end stock, paid end stock, contract and flex flows.
    mat = [[1.,-1.,0.,-1.,-1.],[0.,0.,1.,1.,0.]]
    cap = [(max(ql,batch),qh),(sl,sh),(0.,2.*w),(0.,None),(0.,None)]
    err = abs(qh+A*s0-(r+paid+held)-pick-avail)
    for obj,target in (([0,0,0,1,0],pick),([0,0,0,0,-1],-avail)):
        ans = linprog(obj,A_eq=mat,b_eq=[-A*s0,x+w],A_ub=[[0,-1,1,0,0]],
                      b_ub=[-r],bounds=cap,method='highs-ds')
        require(ans.success,'Exact single-period ledger LP')
        err = max(err,abs(ans.fun-target))
    require(err<E,'Independently attainable pickup and flexible delivery extrema')
    return ((avail,pick),(outer,x-w)),float(err)


def margin(pair,draw,upper,node,par,qrange):
    """Upper bounds. Old buyer stock affects use but not today's acquisition surcharge."""
    omega,unit,floor,P,Q = node[:5]
    qlo,qhi = qrange*Q+np.array([-EPS,EPS])
    f,x = pair
    fhi,xlo = f*Q+EPS,x*Q-EPS
    d = fhi+draw*Q+EPS
    price = P*np.exp(upper)
    require(min(qlo,d,fhi,xlo,unit,price,floor)>0. and d>=fhi and qhi>=qlo,'Positive factors')
    y,w,n = fees.buyer(fhi,d,xlo,price,omega,par)
    pi = fees.use.wt.effective(price,fhi,par)
    # The same Q pays for both workers and ore. Its optimum may be at a boundary.
    q = np.clip(5.*(np.sqrt(w/(5.*unit))-n),qlo,qhi)
    worker = y-w/(n+qhi/5.)
    rem = y-w/(n+q/5.)-unit*q
    a,b = [fees.use.remaining(d,pi,xlo,z,omega,par,True) for z in (qhi,q)]
    err = max(abs(a-worker),abs(b-unit*q-rem))
    require(err<E and worker>=rem and floor>=0.,'CES, wage, labor and materials')
    return np.array([worker,rem,rem-floor])+EPS,float(err)


def ceiling(interval,spot):
    lo,hi = max(spot-B,interval[0]),min(spot+B,interval[1])
    return float(hi) if lo<=hi+E else None


def report(rows):
    if not rows:
        return dict(nodes=0,parents=0,steps=None)
    v = np.array([z['margins'] for z in rows])
    require(v.shape==(len(rows),2,3,3) and np.all(v[:,1]+E>=v[:,0]) and
            np.all(np.diff(v,axis=2)>=-E) and np.all(np.diff(v,axis=3)<=E),'Nested relaxations')
    steps = {}
    for i,name in enumerate(('fixed','outer')):
        steps[name] = {}
        for j,case in enumerate(MODES):
            a = v[:,i,j]
            steps[name][case] = dict(left=(a>=-EPS).sum(0).tolist(),upper=a.max(0).tolist())
    return dict(nodes=len(rows),parents=len({z['j']//8 for z in rows}),steps=steps)


def compute(lab,publish):
    code = signature()
    require(not lab.is_relative_to(ROOT),'Keep private data outside the repository')
    home = ledger.home(lab).parent
    material = read(home/'usage987.json')
    prior = read(home/'repricing991.json')
    require(SEAL(material)==read(fees.use.PUBLIC)['private'] and
            SEAL(prior)==read(quotes.PUBLIC)['private'],'Archived levels and parent identities')
    q,h = fees.cap.denominator(lab)
    old = material['levels']['D']
    take = [0.]+[(rate*(old[0]+5.)-(old[1]-5.))/(q-h) for rate in fees.cap.RATES.values()]
    require(0.<take[1]<take[2],'Downstream upper releases')
    bank,_ = ledger.proof_inputs(lab)
    data,e = quotes.inputs(lab,'A')
    twin,b = quotes.inputs(lab,'B')
    require(ledger.feb.route.hash_inputs(data)==ledger.feb.route.hash_inputs(twin) and e==b,
            'Twin original controls and prices')
    par = read(ledger.feb.demand.buyer.PUBLIC)['parameters']
    spot = data['close'][0,0]
    require(abs(spot-data['settle'][0,0])<E,'Single spot change')
    private,public = {},{}
    reported = read(quotes.PUBLIC)['roots']
    peak = max(e,b)
    for t,k in ledger.GROUPS:
        name = t+'_'+k
        tree = bank[t][:,0]
        rows = tree[::64]
        require(len(rows)==64 and abs(tree-rows.repeat(64,axis=0)).max()<E,
                'Exactly one record per February prefix')
        band = bank[k][0]
        intervals = prior[name]['intervals']
        results = {m:[] for m in MARKETS}
        for j,row in enumerate(rows):
            pairs,err = receipts(row,band)
            peak = max(peak,err)
            opening = data[t][j]
            for market in MARKETS:
                top = spot+B
                if market!='spot':
                    test = quotes.price_ranges(*data[market],opening[5:],False)
                    require(max(abs(test-intervals[market][j]))<E,'Unchanged code and entry quotes')
                    top = ceiling(test,spot)
                    if top is None:
                        continue
                values = []
                for pair in pairs:
                    scores = []
                    for draw in take:
                        value,err = margin(pair,draw,top,opening,par,band[:,0])
                        peak = max(peak,err)
                        scores.append(value.tolist())
                    values.append(scores)
                results[market].append(dict(j=j,margins=values))
        summary = {m:report(rows) for m,rows in results.items()}
        for m,y in summary.items():
            n = 8 if m=='spot' else reported[name][m]['quoted']
            require((y['nodes'],y['parents'])==(8*n,n),'No eligible prefix dropped')
        private[name] = results
        public[name] = summary
    path = lab/'跨期复核993'/'release993.json'
    if publish and not path.exists():
        write_json(path,private)
    require(read(path)==private and signature()==code,'Replay private details')
    r = dict(id=993,code=code,private=SEAL(private),results=public,error=float(peak))
    return dict(r,sha=SEAL(r))


def verify(r):
    require(r['id']==993 and r['code']==signature() and 0.<=r['error']<E and len(r['private'])==64
            and SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Same audit')
    openings = read(quotes.PUBLIC)['roots']
    left = []
    for t,k in ledger.GROUPS:
        name = t+'_'+k
        result = r['results'][name]
        for key in MARKETS:
            y = result[key]
            n = 8 if key=='spot' else openings[name][key]['quoted']
            require((y['parents'],y['nodes'])==(n,n*8) and (y['steps'] is None)==(n==0),
                    'Empty price intersections are not numeric margins')
            if n:
                for mode in ('fixed','outer'):
                    for case in MODES:
                        s = y['steps'][mode][case]
                        a,b,c = s['left']
                        require(0<=c<=b<=a<=8*n and
                                all((count==0)==(v < -EPS) for count,v in zip(
                                    s['left'],s['upper'],strict=True)),'Monotone costs')
        left.append(result['settle']['steps']['outer']['lossless']['left'])
    return left


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Authorized computation')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Same published aggregate')
