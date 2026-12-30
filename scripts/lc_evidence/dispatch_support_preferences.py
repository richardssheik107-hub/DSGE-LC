"""#994. Continuous demand-weight intervals with an endogenous CES wage."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,logit

from . import dispatch_support_release as free
from .record import ROOT, VERIFY, read, require, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_support_preferences_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*free.FILES,free.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_preferences.py']))
EPS,E,B,SEAL = free.EPS,free.E,free.B,free.SEAL
ledger,quotes,fees = free.ledger,free.quotes,free.fees
PAD = 1.e-7
SETS = ('parent','tree')


def signature():
    r = read(REG)
    require(r['id']==994 and (r['threshold'],r['identity'],r['band'],r['boundary_pad'])==
            (EPS,E,B,PAD) and tuple(r['steps'])==free.COSTS and tuple(r['sets'])==SETS,
            'Fixed demand-distance audit')
    free.verify(read(free.PUBLIC))
    return SEAL(fingerprints(FILES))


def supports(weights):
    z = logit(np.asarray(weights)).reshape(8,8)
    lo,hi = z.min(1),z.max(1)
    step = (hi[0]-lo[0])/2.
    require(np.isfinite(z).all() and step>0 and
            abs((hi-lo)/2.-step).max()<E and
            abs(np.sort(z)-np.column_stack([lo]*4+[hi]*4)).max()<E,
            'Exactly two equal-frequency releases at each parent')
    return np.column_stack([lo,hi]).repeat(8,axis=0),np.array([lo.min(),hi.max()]),float(step)


def terms(pair,draw,upper,node,par,qrange):
    omega,unit,floor,P,Q = node[:5]
    f,x = pair
    flow,contract = f*Q+EPS,x*Q-EPS
    use = flow+draw*Q+EPS
    price = fees.use.wt.effective(P*np.exp(upper),flow,par)
    sales = price*use/.15
    qlo,qhi = qrange*Q+np.array([-EPS,EPS])
    tech = par['ab']*par['H']**par['phi']
    coeff = sales**.4/(tech*.6**.6*use**.15*contract**.1)
    return np.array([sales,np.sqrt(par['a0']),1./np.sqrt(coeff),qlo,qhi,unit,floor])


def wage(t,z):
    _,a,b = t[:3]
    w = expit(z)
    require(0.<w<1.,'Interior demand weight')
    def price_index(u):
        return (1.-w)*a*u**5+w*b*u**3-1.
    # u is wage to the power -1/10.
    u = brentq(price_index,0.,1.+max(a**(-.2),b**(-1./3.)),xtol=1.e-14)
    require(abs(price_index(u))<E,'CES wage')
    return u**(-10.)


def envelope(t,left,right,protect=E):
    """The CES root is enclosed by its two endpoints, including the equal-wage case."""
    R,_,b,qlo,qhi,unit,floor = t
    require(left<=right and min(t)>0 and qlo<=qhi,'Positive envelope factors')
    lo,hi = sorted([wage(t,v) for v in (left,right)])
    low = lo-protect
    Y = R*(hi+protect)**.3/(b*expit(left))+protect
    n = (Y-.4*R)/low
    require(low>0 and n>0,'Positive worker block')
    q = np.clip(5.*(np.sqrt(low/(5.*unit))-n),qlo,qhi)
    worker = Y-low/(n+qhi/5.)
    ore = Y-low/(n+q/5.)-unit*q
    return np.array([worker,ore,ore-floor])+EPS


def certify(t,left,right,idx):
    """No monotonicity assumption on disposable resources. Audit a cover of the whole range."""
    require(left<=right,'Nonempty certificate')
    todo = [(left,right)]
    high,n = -np.inf,0
    while todo:
        a,b = todo.pop()
        score = envelope(t,a,b)[idx]
        if score < -EPS:
            n += 1
            high = max(high,score)
        else:
            require(b-a>1.e-11 and n<8192,'Unresolved interval, no rejection')
            mid = (a+b)/2.
            todo.extend(((a,mid),(mid,b)))
    return int(n),float(high)


def distance(t,idx,support,step):
    """Positive distances are certified only through this support's upper endpoint."""
    left,right = support
    def point(z):
        return float(envelope(t,z,z,0.)[idx]+EPS)
    if point(left)>=0.:
        return dict(gap=0.,units=0.,witness=float(left),cells=0,upper=None)
    # A point root seeds the enclosure. It is never a rejection certificate by itself.
    below = left-1.
    for _ in range(3):
        if point(below)>0.:
            break
        below -= 1.
    require(point(below)>0.,'Unbracketed relaxation')
    origin = brentq(point,below,left,xtol=1.e-13)
    width = left-origin
    require(width>PAD and point(origin-PAD)>0.,'Unresolved support boundary')
    count,worst = certify(t,origin+PAD,right,idx)
    return dict(gap=float(width-PAD),units=float((width-PAD)/step),
                witness=float(origin-PAD),cells=count,upper=worst)


def stats(rows):
    if not rows:
        return None
    result = {}
    for key in SETS:
        result[key] = []
        for i in range(3):
            items = [r[key][i] for r in rows]
            failed = [x for x in items if x['cells']]
            result[key].append(dict(left=len(items)-len(failed),n=len(items),
                                    lower=min(x['gap'] for x in items),
                                    units=min(x['units'] for x in items),
                                    intervals=sum(x['cells'] for x in items)))
    return result


def compute(lab,publish):
    code = signature()
    require(not lab.is_relative_to(ROOT),'No private histories in Git')
    home = ledger.home(lab).parent
    info = read(home/'usage987.json')
    old = read(lab/'跨期复核993'/'release993.json')
    require(SEAL(info)==read(fees.use.PUBLIC)['private'] and
            SEAL(old)==read(free.PUBLIC)['private'],'Frozen earlier ledger')
    base,half = fees.cap.denominator(lab)
    levels = info['levels']['D']
    draw = (levels[0]-levels[1]+10.)/(base-half)
    bank,_ = ledger.proof_inputs(lab)
    data,e = quotes.inputs(lab,'A')
    twin,b = quotes.inputs(lab,'B')
    require(ledger.feb.route.hash_inputs(data)==ledger.feb.route.hash_inputs(twin)
            and e==b,'Both original inputs')
    peak = e
    spot = data['close'][0,0]
    par = read(ledger.feb.demand.buyer.PUBLIC)['parameters']
    results,details,steps = {},{},[]
    low_ratio = np.inf
    for tree,survey in ledger.GROUPS:
        name = tree+'_'+survey
        weights = data[tree][:,0]
        parents,common,step = supports(weights)
        steps.append(step)
        band = bank[survey][0]
        rows = bank[tree][::64,0]
        pairs = [free.receipts(r,band)[0][1] for r in rows]
        results[name],details[name] = {},{}
        for mark in free.MARKETS:
            records = []
            for rec in old[name][mark]:
                j = rec['j']
                node = data[tree][j]
                top = spot+B
                if mark!='spot':
                    interval = quotes.price_ranges(*data[mark],node[5:],False)
                    top = free.ceiling(interval,spot)
                    require(top is not None,'Exact quote intersection')
                t = terms(pairs[j],draw,top,node,par,band[:,0])
                # An independent single-crossing check, in addition to interval certification.
                ratio = t[2]/t[1]**.6
                require(ratio>.7**.6,'Wage elasticity sufficient condition')
                low_ratio = min(low_ratio,float(ratio))
                current = logit(weights[j])
                recheck = envelope(t,current,current,0.)
                peak = max(peak,float(abs(recheck-rec['margins'][1][2]).max()))
                result = dict(j=j)
                for label,support in zip(SETS,(parents[j],common),strict=True):
                    out = [distance(t,i,support,step) for i in range(3)]
                    for i,entry in enumerate(out):
                        # Independently solve at the optimistic point with #993's two wage routines.
                        changed = node.copy()
                        changed[0] = expit(entry['witness'])
                        val,err = free.margin(pairs[j],draw,top,changed,par,band[:,0])
                        require(val[i]>=-EPS,'Optimistic endpoint witness')
                        peak = max(peak,err)
                    result[label] = out
                records.append(result)
            results[name][mark] = stats(records)
            details[name][mark] = records
    require(np.ptp(steps)<E and peak<E,'Original demand span and independent resources')
    path = lab/'跨期复核993'/'preferences994.json'
    if publish and not path.exists():
        write_json(path,details)
    require(read(path)==details and code==signature(),'Replay interval evidence')
    out = dict(id=994,code=code,results=results,private=SEAL(details),error=peak,
               step=steps[0],precision=2.*PAD,ratio=low_ratio)
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==994 and r['code']==signature() and len(r['private'])==64 and
            0.<=r['error']<E and r['precision']==2.*PAD and r['step']>0 and r['ratio']>.7**.6 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Preference audit')
    old = read(free.PUBLIC)['results']
    out = []
    for t,k in ledger.GROUPS:
        name = t+'_'+k
        for mark in free.MARKETS:
            base = old[name][mark]
            n = base['nodes']
            result = r['results'][name][mark]
            require((result is None)==(not n),'Empty price support')
            if not n:
                continue
            prior = base['steps']['outer']['lossless']['left']
            for i,(a,b) in enumerate(zip(result['parent'],result['tree'],strict=True)):
                require(prior[i]<=a['left']<=b['left']<=n and b['lower']<=a['lower']+E,
                        'Nested sets')
                for y in (a,b):
                    require(y['n']==n and y['lower']>=0 and abs(y['lower']-r['step']*y['units'])<E
                            and (y['lower']==0.)==(y['left']>0) and y['intervals']>=n-y['left'],
                            'All February addresses and certificates')
            if mark=='settle':
                out.append([s['left'] for s in result['tree']])
    return out


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Authorized replay')
    result = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(result))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    require(result==read(PUBLIC),'Same summary')
