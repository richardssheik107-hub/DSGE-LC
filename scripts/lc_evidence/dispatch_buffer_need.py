"""#771. Minimum extra buyer use at the earlier decision and a stock-direction test."""
import argparse
from fractions import Fraction
from math import exp, isfinite, log
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import dispatch_buyer_test as stock, dispatch_receiving_budget as budget
from .record import ROOT, VERIFY, fingerprints, months, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_buffer_need_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*budget.FILES,budget.PUBLIC,*stock.FILES,stock.PUBLIC,REG,Path(__file__).resolve()]))
canonical,previous,DAYS = budget.canonical,budget.previous,budget.DAYS
TOL = 1.e-8
FOCUS = ('2024-08','2024-11','2025-05')
A = (1.,.99)
RADII = (.5,2.)
MODES = ('lossless','survival')
CLOCKS = ('parent_start','announcement','score')


def signature():
    spec = read(REG)
    require(spec['id']==771 and spec['basis']==[749,762,764,765,768,769]
            and spec['tolerance']==TOL==budget.TOL and tuple(spec['focus'])==FOCUS
            and tuple(spec['survival'])==A and tuple(spec['radius_tonnes'])==RADII
            and list(RADII)==stock.registration()['radius_tonnes']
            and tuple(d for d in months(*spec['calendar']) if d not in spec['excluded'])==DAYS
            and spec['checks']==dict(windows=len(DAYS),parents=sum(map(previous.src.size,DAYS)))
            and len(DAYS)==20,'Signed earlier windows, input clocks and thresholds')
    return canonical(fingerprints(FILES))


def interval(opening,bounds):
    lo,hi,cap = previous.observation(opening,bounds)
    left,right = cap-min(cap,hi),cap-max(0.,lo)
    require(0.<=left<=right and right>0.,'Nonempty original shipment interval')
    return float(left),float(right)


def clearing(r,f,z):
    """Interior f and d=f+z. The marginal receipt price depends on f alone."""
    ell,s,omega,eps = (r[k] for k in ('alpha_n','alpha_s','omega','epsilon'))
    require(all(isfinite(x) for x in (f,z)) and f>0. and z>=0. and
            0.<s<1.-ell<1. and 0.<omega<1. and eps>1. and r['flex_k']>=0.
            and min(r[k] for k in ('Q','al','a0','P','A','picked','alpha_c','flex_star'))>0.
            and r['chi']==r['eta']==r['gamma_W']==1.,'Positive CES technology and signed labor rule')
    d = f+z
    price = r['P']+r['flex_k']*max(f-r['flex_star'],0.)
    revenue = price*d/s
    B = r['A']*ell**ell*d**s*r['picked']**r['alpha_c']
    coef = revenue**(1.-ell)/B
    def index(log_w):
        return np.logaddexp(log(1.-omega)+(1.-eps)*(log_w-log(r['a0'])),
                            log(omega)+(1.-eps)*(log(coef)+ell*log_w))
    w = exp(brentq(index,-80.,80.,xtol=1.e-14))
    pb = coef*w**ell
    output = revenue*pb**(eps-1.)/omega
    N = (output-(1.-ell)*revenue)/w+r['Q']/r['al']
    cw = w/N
    require(min(output,N,w,cw)>0. and abs(index(log(w)))<1.e-11
            and abs(output-revenue-(1.-omega)*(w/r['a0'])**(1.-eps)*output)<1.e-10*output,
            'Exact final-good index, labor and expenditure identity')
    return dict(output=output,consumption_W=cw,wage=w,nw=N,price=price,pb=pb,revenue=revenue)


def cost(r,f):
    """Incremental real expenses only. No imputed cost on the new inventory."""
    I = r['free']+r['flex']-f
    require(I>=-1.e-10,'No unbacked supplier shipments')
    U = budget.src.urgency(r,f)
    delta = budget.cost(r,I,U,f)-budget.cost(r,r['free'],r['U'],r['flex'])
    slope = (-r['storage_linear']-r['storage_quadratic']*I-r['k_stock']*(I-r['free0'])
             +r['share']*U+r['flex_k']*max(f-r['flex_star'],0.))
    return float(delta),float(slope)


def room(r,f,z):
    m = clearing(r,f,z)
    return float(m['output']-m['consumption_W']+r['consumption_W']-r['output']
                 +sum(r['owner_consumption'])-cost(r,f)[0])


def need(r,left,right):
    """Lower bound across the whole feasible f interval, using the #769 tolerance.

    With d=f+z, revenue R=pi(f)*d/s. The CES coefficient rises in each
    argument, so w falls and p_B rises. Both total expenditure Y and Y-R
    rise, labor increases and c_W falls. Thus dY/df >= P/s at fixed z,
    including both one-sided derivatives. The convex cost slope is largest
    at right. At fixed f even dY/dz >= P/s and costs stay unchanged.
    """
    require(0.<=left<=right and right>0. and r['u']>0. and 0.<r['share']<1.
            and min(r[k] for k in ('storage_linear','storage_quadratic','k_stock','flex_k'))>=0.,
            'Convex physical costs')
    slope = r['P']/r['alpha_s']-cost(r,right)[1]
    require(slope>0.,'Positive resource slope over the entire interval')
    margin = room(r,right,0.)
    z = 0.
    if margin < -TOL:
        # Global derivative lower bound supplies a bracket without a stock assumption.
        upper = 2.*(-margin-TOL)*r['alpha_s']/r['P']
        z = brentq(lambda extra:room(r,right,extra)+TOL,0.,upper,xtol=1.e-15)
        require(z>0.,'Strict stock requirement')
    edge = room(r,right,z)
    require((z==0. and edge>=-TOL) or (z>0. and abs(edge+TOL)<1.e-11),
            'Exact nonnegative infimum with the registered allowance')
    return dict(fmin=left,fmax=right,margin=margin,slope=float(slope),z=float(z),
                ratio=float(z/r['Q']),edge=edge)


def parent(r,opening,window,old,baseline):
    require(budget.solve(r,opening,window,old)==baseline,'Reproduce all signed #769 checks')
    for key in ('P','Q','batch','picked','free','free0','flex','U','reserve'):
        require(abs(r[key]-opening[key])<1.e-10,'One physical parent across ledgers')
    result = need(r,*interval(opening,window))
    require(abs(result['margin']-baseline['margins'][4])<1.e-10
            and abs(result['slope']-baseline['slope'])<1.e-10
            and (result['z']==0.)==baseline['flags'][4]
            and abs(room(r,r['flex'],0.)-sum(r['owner_consumption']))<1.e-9,
            'Unchanged original solution, failures and zero-draw benchmark')
    return dict(result,pair=int(r['pair']),parent=int(r['parent']),original=baseline)


def endpoints(day):
    """Calendar pair for the decision immediately BEFORE the first score."""
    shift = previous.src.vintage.survey.month_offset
    return shift(day,-2),shift(day,-1)


def direction(before,after,a,radius):
    """-1 cannot supply a positive draw, 0 ambiguous, +1 strictly positive."""
    x,y,s,h = (Fraction(str(v)) for v in (before,after,a,radius))
    require(min(x,y)>h>=0 and 0<s<=1,'Positive buyer stocks and admissible loss')
    if s*(x+h)<=y-h:
        return -1
    return int(s*(x-h)>y+h)


def directions(x,y):
    return {key:[direction(x,y,a,r) for r in (0.,*RADII)] for key,a in zip(MODES,A,strict=True)}


def coverage(day):
    x,y = endpoints(day)
    return {r['cover']:[d for d in (x,y) if r['first']<=d<=r['last']]
            for r in stock.registration()['reports']}


def history(day,tables,clock):
    dates = endpoints(day)
    cuts = dict(parent_start=dates[1]+'-01',announcement=clock['printed']['target_announcement'].isoformat(),
                score=clock['score'].isoformat())
    raw = {issue:{d:values[d] for d in dates if d in values} for issue,values in tables.items()}
    require({s:list(v) for s,v in raw.items()}==coverage(day),'Exact historical endpoints only')
    return dict(cuts=cuts,issues=raw)


def classify(day,cuts,editions):
    valid = sorted(s for s,item in editions.items() if item is not None)
    chosen = valid[-1] if valid else None
    first = valid[0] if valid else None
    visible = {k:max((s for s in valid if s<cut),default=None) for k,cut in cuts.items()}
    def timing(s):
        return {k:('missing' if s is None else 'before' if s<cut else 'after' if s>cut else 'same_day')
                for k,cut in cuts.items()}
    return dict(months=list(endpoints(day)),first=first,latest=chosen,earlier_cover=visible,
                first_clock=timing(first),latest_clock=timing(chosen),
                changed=any(editions[s]!=editions[first] for s in valid),editions=editions)


def published_stock(day,item):
    versions = {s:directions(*v.values()) if len(v)==2 else None for s,v in item['issues'].items()}
    levels = {tuple(v.values()) for v in item['issues'].values() if len(v)==2}
    missing = {s:[d for d in endpoints(day) if d not in v] for s,v in item['issues'].items()}
    return dict(classify(day,item['cuts'],versions),revised=len(levels)>1,missing=missing)


def tabulate(records):
    positive = [r for r in records if r['ratio']>0.]
    return dict(n=len(records),need=len(positive),minimum=min(r['ratio'] for r in records),
                maximum=max(r['ratio'] for r in records),slope=min(r['slope'] for r in records),
                edge_error=max((abs(r['edge']+TOL) for r in positive),default=0.))


def report(rows,stocks):
    all_need = [d for d in DAYS if rows[d]['minimum']>0.]
    def screen(mode,width):
        def blocked(d,stamp):
            return stamp is not None and stocks[d]['editions'][stamp][mode][width]==-1
        relevant = [d for d in DAYS if rows[d]['need']]
        fail = [d for d in relevant if blocked(d,stocks[d]['latest'])]
        same = [d for d in relevant if stocks[d]['latest'] and
                all(blocked(d,s) for s,v in stocks[d]['editions'].items() if v is not None)]
        return dict(blocked=sum(rows[d]['need'] for d in fail),
                    windows=[d for d in fail if d in all_need],
                    all_issues_blocked=sum(rows[d]['need'] for d in same),
                    all_issues_windows=[d for d in same if d in all_need])
    return dict(parents=sum(r['n'] for r in rows.values()),need=sum(r['need'] for r in rows.values()),
                windows=all_need,partial=sum(0<r['need']<r['n'] for r in rows.values()),
                complete=sum(r['latest'] is not None for r in stocks.values()),
                switched=sum(r['first']!=r['latest'] for r in stocks.values()),
                revised=sum(r['revised'] for r in stocks.values()),
                coverage={s:sum(not r['missing'][s] for r in stocks.values())
                          for s in stocks[DAYS[0]]['editions']},
                changed=sum(r['changed'] for r in stocks.values()),
                earlier={k:sum(r['earlier_cover'][k] is not None for r in stocks.values()) for k in CLOCKS},
                **{mode:[screen(mode,i) for i in range(3)] for mode in MODES})


def build(rows,stocks,seal):
    return dict(id=771,source=signature(),private_sha=seal,rows=rows,stocks=stocks,
                summary=report(rows,stocks))


def verify_history(d,item):
    known = coverage(d)
    editions,visible = item['editions'],item['earlier_cover']
    valid = sorted(s for s,v in known.items() if len(v)==2)
    require(set(item)=={'months','first','latest','earlier_cover','first_clock','latest_clock',
                        'changed','editions','revised','missing'}
            and type(item['revised']) is bool and type(item['changed']) is bool
            and item['changed']<=item['revised']<=(len(valid)>1)
            and item['missing']=={s:[m for m in endpoints(d) if m not in v] for s,v in known.items()}
            and tuple(editions)==tuple(known) and tuple(visible)==CLOCKS
            and item['months']==list(endpoints(d))
            and item['first']==(valid[0] if valid else None)
            and item['latest']==(valid[-1] if valid else None)
            and item['changed']==any(editions[s]!=editions[valid[0]] for s in valid)
            and visible['parent_start']==max((s for s in valid if s<item['months'][1]+'-01'),default=None)
            and all(s is None or s in valid for s in visible.values())
            and [s or '' for s in visible.values()]==sorted(s or '' for s in visible.values()),
            'Whole same-issue history, partial vintages and clock ordering')
    for name in ('first','latest'):
        timing = item[name+'_clock']
        require(tuple(timing)==CLOCKS and all(v in ('before','same_day','after','missing')
                and (v=='missing')==(not valid)
                and (v=='before')==(visible[k] is not None and item[name]<=visible[k])
                for k,v in timing.items()),'Earliest and latest cover dates against each cutoff')
    for s,v in editions.items():
        if s not in valid:
            require(v is None,'Never fill an incomplete historical pair')
            continue
        require(tuple(v)==MODES and all(len(v[k])==3 for k in MODES)
                and all(a>=b for a,b in zip(v['lossless'],v['survival'],strict=True)),
                'Survival weakly reduces the possible draw')
        for signs in v.values():
            require(len(signs)==3 and all(type(v) is int for v in signs)
                    and signs[0] in (-1,1) and all(y in (-1,0,1) and y in (0,x)
                    for x,y in zip(signs,signs[1:])),'Nested display intervals')


def verify(body):
    old = read(budget.PUBLIC)
    budget.verify(old)
    stock.verify(read(stock.PUBLIC))
    rows,stocks,seal = body['rows'],body['stocks'],body['private_sha']
    require(tuple(rows)==tuple(stocks)==DAYS and len(seal)==64 and set(seal)<=set('0123456789abcdef'),
            'Original signed dates and private receipt')
    for d,r in rows.items():
        base = old['rows'][d]
        require(set(r)=={'n','need','minimum','maximum','slope','edge_error'}
                and r['n']==base['n'] and r['need']==r['n']-base['counts'][4]
                and 0.<=r['minimum']<=r['maximum'] and isfinite(r['maximum'])
                and (r['minimum']>0.)==(r['n']==r['need']) and (r['maximum']>0.)==(r['need']>0)
                and 0.<r['slope'] and isfinite(r['slope']) and 0.<=r['edge_error']<1.e-11,
                'Original E38 failures, monotone rows and nonnegative lower bounds')
        verify_history(d,stocks[d])
    require(body==build(rows,stocks,seal),'Registered independent aggregate')
    return canonical(body)


def evaluate(study,lab,edition):
    old = read(budget.PUBLIC)
    budget.verify(old)
    stock.verify(read(stock.PUBLIC))
    before = read(lab/'budget769'/f'details{edition}.json')
    prior = read(lab/'parent765'/f'details{edition}.json')
    bands = read(lab/'scale762'/f'details{edition}.json')
    require(canonical(before)==old['private_sha'] and canonical(prior)==read(previous.PUBLIC)['private_sha']
            and canonical(bands)==read(previous.scale.PUBLIC)['private_sha'],'Signed parent and E38 receipts')
    tables = stock.stocks(study,stock.registration())
    clock = previous.scale.clock.snapshot(study)
    records,history_rows = {},{}
    for (d,panel),(day,base) in zip(budget.src.load(lab,edition),previous.src.load(lab,edition),strict=True):
        require(d==day,'Signed parent roster')
        if d not in DAYS:
            continue
        def row(block,i):
            return {k:v[i] for k,v in block.items()}
        records[d] = [parent(row(panel,i),row(base,i),bands[d]['interval'],prior[d][i],before[d][i])
                      for i in range(previous.src.size(d))]
        history_rows[d] = history(d,tables,clock[d])
    details = dict(rows=records,stocks=history_rows)
    rows = {d:tabulate(values) for d,values in records.items()}
    stocks = {d:published_stock(d,values) for d,values in history_rows.items()}
    body = build(rows,stocks,canonical(details))
    verify(body)
    return body,details


def run(study,lab,edition,publish):
    lab = lab.resolve()
    folder = lab/'need771'
    require(edition in ('A','B') and not lab.is_relative_to(ROOT) and folder.resolve()==folder
            and not study.resolve().is_relative_to(ROOT) and (not publish or edition=='B'),
            'Dedicated private results, publish only after the second independent read')
    body,details = evaluate(study,lab,edition)
    folder.mkdir(exist_ok=True)
    for key,item in [('details',details),('summary',body)]:
        path = folder/f'{key}{edition}.json'
        require(path.resolve()==path,'Dedicated result file')
        if not path.exists():
            write_json(path,item)
        require(read(path)==item,'Immutable result')
        if edition=='B':
            require(read(folder/f'{key}A.json')==item,'Two complete editions agree')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Same public aggregate')
    print(edition,verify(body))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path)
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(bool(args.study)==bool(args.lab)==bool(args.edition) and (not args.publish or args.edition=='B'),
            'Use signed A and B for a private run, or no arguments for public validation')
    if args.lab:
        run(**vars(args))
    else:
        print('Portable evidence only',verify(read(PUBLIC)))
