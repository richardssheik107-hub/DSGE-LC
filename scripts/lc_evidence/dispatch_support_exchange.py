"""#996. A free exchange of input uses must equate their marginal products."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import dispatch_support_composition as split
from .record import ROOT, VERIFY, read, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_exchange_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*split.FILES,split.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_exchange.py']))
EPS,E,B,SEAL,PAD = split.EPS,split.E,split.B,split.SEAL,split.PAD
free,ledger,quotes,fees = split.free,split.ledger,split.quotes,split.fees


def signature():
    r = read(REG)
    require(r['id']==996 and (r['threshold'],r['identity'],r['band'],r['protection'])==
            (EPS,E,B,PAD) and tuple(r['steps'])==free.COSTS and
            r['conditions']==[a+'_'+b for a in fees.cap.RATES for b in ('center','wide')],
            'Same January openings, units and stock sensitivities')
    split.verify(read(split.PUBLIC))
    return SEAL(fingerprints(FILES))


def allocation(total,r):
    require(total>0. and r>0.,'Interior uses')
    x = total/(1.+1.5*r)
    d = total-x
    require(abs(2.*d/(3.*x)-r)<E and min(d,x)>0.,'Marginal product ratio')
    return d,x


def flows(row,band,stock,a):
    q,s,s0,x,f,i0,w0,w,reserve,batch,f0 = row
    (pair,_),err = free.receipts(row,band)
    fmax,pick = pair
    H,K = stock
    gain = a*H-K
    max_departure = band[1,0]+free.A*s0-band[0,1]*s0
    min_flex = band[0,0]+free.A*s0-band[1,1]*s0-(x+w)
    require(min_flex>0. and gain>0. and fmax>=min_flex and
            max_departure+E>=fmax+pick,'Positive flexible receipts and maximum total throughput')
    return pair,float(max_departure+gain),err


def equal_use(pi,amount,node,par,q):
    """Substitute optimized input proportions directly into the single composite technology."""
    omega = node[0]
    sales = 4.*pi*amount
    factor = par['ab']*par['H']**par['phi']*.6**.15*.4**.1*amount**.25
    def account(w):
        n = .6*sales/w
        good = factor*n**.6
        pb = sales/good
        p0 = w/par['a0']
        y0 = good*(1.-omega)/omega*(pb/p0)**1.5
        labor = n+y0/par['a0']+q/5.
        return (1.-omega)/np.sqrt(p0)+omega/np.sqrt(pb)-1.,p0*y0+sales-w/labor
    w = brentq(lambda v:account(v)[0],.0001,1000.,xtol=1.e-14)
    err,margin = account(w)
    require(abs(err)<E,'Composite price index')
    return margin


def margins(total,fmax,upper,node,par,qrange,r):
    omega,unit,floor,P,Q = node[:5]
    qlo,qhi = qrange*Q+np.array([-EPS,EPS])
    volume = total*Q+EPS
    flow = fmax*Q+EPS
    price = P*np.exp(upper)
    d,x = allocation(volume,r)
    y,w,n = fees.buyer(flow,d,x,price,omega,par)
    q = np.clip(5.*(np.sqrt(w/(5.*unit))-n),qlo,qhi)
    worker = y-w/(n+qhi/5.)
    left = y-w/(n+q/5.)-unit*q
    pi = fees.use.wt.effective(price,flow,par)
    err = abs(fees.use.remaining(d,pi,x,q,omega,par,True)-q*unit-left)
    if r==1.:
        err = max(err,abs(equal_use(pi,volume,node,par,qhi)-worker))
    require(err<E,'Two-use demand, original labor identities and composite technology')
    return np.array([worker,left,left-floor])+EPS,float(err)


def critical(score,sample):
    base = score(1.)
    result = []
    for j in range(3):
        if base[j]>=-EPS:
            result.append(None)
            continue
        # A positive physical witness from #995 supplies a finite bracket for this outer bound.
        upper = sample[j]
        require(upper>1. and score(upper)[j]>=-EPS,'Earlier #995 witness brackets root')
        root = brentq(lambda r:score(r)[j]+EPS,1.,upper,xtol=1.e-13)
        require(root>1.+PAD and score(root-PAD)[j]<-EPS and score(root+PAD)[j]>-EPS,
                'Certified outward margin around the ratio root')
        result.append(float(root-PAD))
    return base.tolist(),result


def record(row,band,stock,a,upper,node,par,prior):
    pair,total,err = flows(row,band,stock,a)
    ratios = []
    for case in prior:
        require(case is not None,'Positive #995 witness')
        d,x = split.use(pair,stock,a,case[1])
        ratios.append((2./3.)*d/x)
    def objective(r):
        nonlocal err
        result,error = margins(total,pair[0],upper,node,par,band[:,0],r)
        err = max(err,error)
        return result
    base,required = critical(objective,ratios)
    return dict(equality=base,required=required,earlier=ratios),err


def summarize(records):
    out = []
    for i in range(3):
        high = max(item['equality'][i] for item in records)
        failed = [item['required'][i] for item in records if item['required'][i] is not None]
        out.append(dict(n=len(records),rejected=len(failed),maximum=high,
                        minimum=min(failed) if len(failed)==len(records) else None))
    return out


def compute(lab,publish):
    code = signature()
    require(not lab.is_relative_to(ROOT),'No private files in the working copy')
    previous = read(lab/'跨期复核993'/'composition995.json')
    inv = read(ledger.home(lab).parent/'usage987.json')
    require(SEAL(previous)==read(split.PUBLIC)['private'] and
            SEAL(inv)==read(fees.use.PUBLIC)['private'],'Same stock and previous examples')
    H,K = inv['levels']['D'][:2]
    base,half = fees.cap.denominator(lab)
    measures = {'center':(H/base,K/base),'wide':((H+5.)/(base-half),(K-5.)/(base-half))}
    bank,_ = ledger.proof_inputs(lab)
    data,err = quotes.inputs(lab,'A')
    twin,err2 = quotes.inputs(lab,'B')
    require(ledger.feb.route.hash_inputs(data)==ledger.feb.route.hash_inputs(twin)
            and err==err2,'Identical openings, prices and materials')
    par = read(ledger.feb.demand.buyer.PUBLIC)['parameters']
    spot = data['settle'][0,0]
    results,details = {},{}
    for tree,survey in ledger.GROUPS:
        group = tree+'_'+survey
        rows = bank[tree][::64,0]
        band = bank[survey][0]
        fields,proofs = {},{}
        for rule,a in fees.cap.RATES.items():
            for label,stock in measures.items():
                key = rule+'_'+label
                report = []
                for item in previous[group][key]:
                    j = item['j']
                    node = data[tree][j]
                    interval = quotes.price_ranges(*data['settle'],node[5:],False)
                    top = free.ceiling(interval,spot)
                    require(top is not None,'Same opening price')
                    outcome,delta = record(rows[j],band,stock,a,top,node,par,item['tests'])
                    err = max(err,delta)
                    report.append(dict(j=j,**outcome))
                fields[key] = summarize(report)
                proofs[key] = report
        results[group] = fields
        details[group] = proofs
    path = lab/'跨期复核993'/'exchange996.json'
    if publish and not path.exists():
        write_json(path,details)
    require(read(path)==details and code==signature(),'Full replay')
    out = dict(id=996,code=code,private=SEAL(details),results=results,error=err)
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==996 and r['code']==signature() and len(r['private'])==64 and
            0.<=r['error']<E and SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],
            'Free exchange audit')
    earlier = read(split.PUBLIC)['results']
    rejected = []
    for t,k in ledger.GROUPS:
        name = t+'_'+k
        for condition in read(REG)['conditions']:
            block = r['results'][name][condition]
            require(len(block)==3,'Three expense levels')
            last = np.inf
            for y,past in zip(block,earlier[name][condition],strict=True):
                require(y['n']==past['total'] and 0<=y['rejected']<=y['n'] and
                        (y['minimum'] is not None)==(y['maximum']<-EPS)==(y['n']==y['rejected'])
                        and (y['minimum'] is None or y['minimum']>1.) and y['maximum']<=last+E,
                        'No missing address or false lower bound')
                last = y['maximum']
        rejected.append(r['results'][name]['original_center'][0]['rejected'])
    return rejected


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    opt = parser.parse_args()
    require(opt.lab or not opt.publish,'Authorized replay')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Same public result')
