"""#995. Can storing newly received contract material change the resource rejection?"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import dispatch_support_preferences as last
from .record import ROOT, VERIFY, read, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_composition_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*last.FILES,last.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_composition.py']))
EPS,E,B,SEAL = last.EPS,last.E,last.B,last.SEAL
free,ledger,quotes,fees = last.free,last.ledger,last.quotes,last.fees
PAD = 1.e-7


def signature():
    r = read(REG)
    require(r['id']==995 and (r['threshold'],r['identity'],r['band'],r['protection'])==
            (EPS,E,B,PAD) and r['seller_survival']==free.A and
            r['buyer_survival']==list(fees.cap.RATES.values()) and tuple(r['steps'])==free.COSTS,
            'Same prior, inventory treatments and gates')
    last.verify(read(last.PUBLIC))
    return SEAL(fingerprints(FILES))


def use(pair,stock,a,u,initial=0.):
    """No relabeling across buyer inventories. Everything is measured in January Q."""
    f,X = pair
    H,K = stock
    ending = a*initial+u
    require(0.<=initial<=H and 0.<=ending<=K,'Covered delivered contract lots')
    d = f+a*(H-initial)-(K-ending)
    x = X+a*initial-ending
    require(min(d,x)>0. and abs(d+x-f-X-a*H+K)<E and abs(x-X+u)<E,
            'Positive inputs and unchanged total use')
    return d,x


def source(row,band,pair):
    """Construct one factory ledger at the extremal Q, f and X, including the paid lot."""
    f,X = pair
    q,s,s0,x,_,i0,_,w,reserve,batch,_ = row
    prod = band[1,0]
    paid = x+w-X
    end = free.A*i0+prod-batch-f
    total = end+paid+reserve
    err = max(0.,-paid,paid-2.*w,-end,batch-prod,band[0,1]*s0-total,
              total-band[1,1]*s0,abs(prod+free.A*s0-X-f-total))
    require(err<E,'One physical factory ledger')
    return float(err)


def trial(pair,stock,a,upper,node,par,qrange,baseline):
    f,X = pair
    H,K = stock
    omega,unit,floor,P,Q = node[:5]
    gain = a*H-K
    q = Q*qrange[1]
    price = P*np.exp(upper)
    pi = fees.use.wt.effective(price,f*Q,par)
    eps = [0.]
    def optimistic(u):
        # Relax the common Q in deliveries and production expenses as in #993.
        vec,err = free.margin((f,X-u),gain+u,upper,node,par,qrange)
        eps[0] = max(eps[0],err)
        return vec
    def feasible(u):
        d,x = use(pair,stock,a,u)
        net = fees.use.remaining(Q*d,pi,Q*x,q,omega,par,True)
        return np.array([net,net-q*unit,net-q*unit-floor])
    base = optimistic(0.)
    require(np.max(abs(base-baseline))<E and max(base)<-EPS and gain>0.,
            'Original #993 rejection at U=0')
    # Any amount above this search segment is left unresolved, never counted as a rejection.
    cap = min(K,X)-PAD
    require(cap>2.*PAD,'Nonempty positive physical interval')
    end = feasible(cap)
    outcome = []
    for j in range(3):
        if end[j]<=EPS:
            outcome.append(None)
            continue
        lo = brentq(lambda u:optimistic(u)[j]+EPS,0.,cap,xtol=1.e-13)-PAD
        point = brentq(lambda u:feasible(u)[j]-EPS,0.,cap,xtol=1.e-13)+PAD
        require(0.<lo<=point<min(K,X) and optimistic(lo)[j]<-EPS and feasible(point)[j]>EPS,
                'Protected lower bound and same-output witness')
        # A second feasible initial composition must give exactly the same flows.
        extra = min(H,(K-point)/a)/2.
        d,x = use(pair,stock,a,point,extra)
        market = fees.buyer(f*Q,d*Q,x*Q,price,omega,par)
        y,w,n = market
        check = y-w/(n+q/5.)-[0.,unit*q,unit*q+floor][j]
        eps[0] = max(eps[0],abs(check-feasible(point)[j]))
        require(check>EPS and eps[0]<E,'Recomputed CES surplus')
        outcome.append([float(lo),float(point),float(point/X),float(check)])
    return outcome,float(eps[0])


def summary(rows):
    answer = []
    for i,cost in enumerate(free.COSTS):
        vals = [r['tests'][i] for r in rows if r['tests'][i] is not None]
        n = len(vals)
        z = dict(total=len(rows),witnesses=n,unresolved=len(rows)-n)
        if n:
            v = np.asarray(vals)
            z.update(witness_min=float(v[:,1].min()),witness_max=float(v[:,1].max()),
                     share_at_min=float(v[v[:,1].argmin(),2]),
                     worst_width=float(max(v[:,1]-v[:,0])))
            if n==len(rows):
                z['lower'] = float(v[:,0].min())
        answer.append(z)
    return answer


def compute(lab,publish):
    code = signature()
    require(not lab.is_relative_to(ROOT),'Authorized space only')
    previous = read(lab/'跨期复核993'/'release993.json')
    inv = read(ledger.home(lab).parent/'usage987.json')
    require(SEAL(previous)==read(free.PUBLIC)['private'] and
            SEAL(inv)==read(fees.use.PUBLIC)['private'],'Earlier aggregate and invoice tree')
    H,K = inv['levels']['D'][:2]
    base,half = fees.cap.denominator(lab)
    measures = {'center':(H/base,K/base),'wide':((H+5.)/(base-half),(K-5.)/(base-half))}
    bank,_ = ledger.proof_inputs(lab)
    data,e = quotes.inputs(lab,'A')
    twin,b = quotes.inputs(lab,'B')
    require(ledger.feb.route.hash_inputs(data)==ledger.feb.route.hash_inputs(twin)
            and e==b,'Both calibrated openings')
    par = read(ledger.feb.demand.buyer.PUBLIC)['parameters']
    spot = data['settle'][0,0]
    results,details = {},{}
    peak = max(e,b)
    for tree,survey in ledger.GROUPS:
        group = tree+'_'+survey
        rows = bank[tree][::64,0]
        band = bank[survey][0]
        record = previous[group]['settle']
        fields,proofs = {},{}
        for ix,(rule,a) in enumerate(fees.cap.RATES.items(),1):
            for label,stock in measures.items():
                key = rule+'_'+label
                report = []
                for item in record:
                    j = item['j']
                    node = data[tree][j]
                    interval = quotes.price_ranges(*data['settle'],node[5:],False)
                    top = free.ceiling(interval,spot)
                    require(top is not None,'Same conditional market')
                    (pair,_),err = free.receipts(rows[j],band)
                    peak = max(peak,err,source(rows[j],band,pair))
                    # Compare centers with the wide rejection independently before the root search.
                    baseline = np.array(item['margins'][0][ix])
                    if label=='center':
                        ref,_ = free.margin(pair,a*stock[0]-stock[1],top,node,par,band[:,0])
                        require(np.all(ref<=baseline+E),'More favorable stock draw in the wide case')
                        baseline = ref
                    row,err = trial(pair,stock,a,top,node,par,band[:,0],baseline)
                    peak = max(peak,err)
                    report.append(dict(j=j,tests=row))
                fields[key] = summary(report)
                proofs[key] = report
        results[group] = fields
        details[group] = proofs
    path = lab/'跨期复核993'/'composition995.json'
    if publish and not path.exists():
        write_json(path,details)
    require(read(path)==details and code==signature(),'Replay ledger and fixed gates')
    out = dict(id=995,code=code,private=SEAL(details),results=results,error=peak)
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==995 and r['code']==signature() and len(r['private'])==64 and
            0.<=r['error']<E and SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],
            'Two-account audit')
    original = read(free.PUBLIC)['results']
    outcome = []
    for t,k in ledger.GROUPS:
        key = t+'_'+k
        n = original[key]['settle']['nodes']
        group = r['results'][key]
        require(len(group)==4,'Two measurements and two survival cases')
        for name,stats in group.items():
            require(len(stats)==3,'Cost layers')
            for z in stats:
                require(z['total']==n==z['witnesses']+z['unresolved'] and
                        (z['unresolved']==0)==('lower' in z),'Only complete lower bounds')
                if z['witnesses']:
                    require(0.<z['witness_min']<=z['witness_max'] and
                            0.<z['share_at_min']<1. and z['worst_width']>0.,
                            'Positive new inventory at a feasible partial ledger')
                if 'lower' in z:
                    require(0.<z['lower']<=z['witness_min'],'Lower bound versus realized witness')
        outcome.append(group['original_center'][-1]['witnesses'])
    return outcome


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    opt = parser.parse_args()
    require(opt.lab or not opt.publish,'Authorized replay')
    report = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(report))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    require(report==read(PUBLIC),'Same public summary')
