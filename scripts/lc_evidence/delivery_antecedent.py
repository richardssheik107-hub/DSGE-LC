"""Joint predecessor audit for one signed-root source at a time (#489 or #495).

run(source, version, entries, dest) consumes (tree, opening_month, x16, u16).
For unavailable roots use None and optionally append a private failure label.
A callable entries(ix,mode) may return a separate iterable for each design.
Only compare(A,B) returns the disclosure table. Source witness certification
and the independent reconstruction of A and B remain the caller's responsibility.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import delivery_closure_solve as solve, delivery_collateral as collateral
from . import delivery_reverse as reverse
from .record import ROOT, digest, finish, fingerprints, months, private_directory, read, require, rows

closure = solve.c
DESIGNS = tuple(reverse.parent.r.keys())
# #480 excludes April 2025. March 2026 shares the December opening with February.
MONTHS = tuple(m for m in months('2024-06','2026-09') if m not in ('2025-02','2026-01'))
KEYS = tuple((i,mode,m) for i,mode in DESIGNS for m in MONTHS)
FILES = list(dict.fromkeys([*collateral.FILES,*solve.FILES,Path(__file__).resolve()]))
MISSING = ('missing_pair','missing_source','incomplete_support')
FAILURES = ('solver_failed','verification_failed','no_witness','other_failure','prior_not_closed',
            'prior_condition','future_condition','audit_error')
STAGES = ('reverse','collateral','physical','production','history','budget','anchor','equal_feed')
STATES = ('compatible','contradicted','ambiguous','ineligible','not_tested')
WHY = set("""
necessary_only inherited_debt_below_floor negative_inherited_quantity near_nonpositive_order
near_start_or_producer_debt_boundary no_strictly_interior_project_start binding_producer_debt_floor
negative_project_cost_or_value near_nonpositive_project_cost_or_value downstream_debt_at_floor
downstream_debt_ambiguous negative_free_stock near_free_stock_corner negative_advance_margin
near_advance_margin_boundary empty_nonnegative_stock near_zero_stock_interval
no_positive_collateral_slack near_collateral_boundary empty_shipment_window near_shipment_boundary
worker_debt_below_floor insufficient_worker_budget near_worker_budget near_physical_boundary
unsupported_cost_curvature
""".split())
for _name in ('positive_history','project_cost','project_value','receipts','closing_feed',
              'rate_room','productive_ceiling','toll_width'):
    WHY.update((_name,'near_'+_name))


def modules():
    from . import delivery_production as production
    from . import delivery_budget as budget
    return production,budget


def sources(inputs=()):
    production,budget = modules()
    return list(dict.fromkeys([*FILES,*production.FILES,*budget.FILES,*[(ROOT/f).resolve() for f in inputs]]))


def prior(t,x,u):
    """Replay the four common conditions on 16 signs, with the original position projection."""
    m = t.m
    y = m.positive_anchor*np.exp(u[:,:24])
    weights = y[:,8:11]**(-np.asarray(m.p.gamma[1:]))
    weights /= weights.sum(0)
    price = y[:,4]@weights
    plan = x[0,17]-y[:,0]@weights[:,0]
    h = np.r_[x[0,14:16],-x[0,14:16].sum()]
    quote = x[0,16]
    error = price-quote
    excess = 0.
    if t.mode=='near':
        out,_ = reverse.parent.risk.intervals(h[None,:],price[None,:],np.array([quote]),t.volume,t.unit)
        error = out[0]
        excess = max(0.,float(max(abs(h))-t.volume))
    residual = np.r_[error,plan]
    reverse.check(residual,closure.reduced(t,x[0,closure.SUB],u[::2]),reverse.STATE,
                  'Full support and compressed parent equations')
    scaled = abs(residual/closure.units(t))
    require(np.isfinite(scaled).all() and min(quote,x[0,17])>0.,'Finite prior contract and plan')
    return dict(plan=float(scaled[3]),portfolio=float(max(scaled[:3])),excess=excess,
                peak=float(max(max(abs(residual)),max(scaled),excess)))


def inspect(source,t,month,x,u,failure=None):
    row = dict(ix=int(t.ix),mode=t.mode,month=month,outcome='complete',detail='',support='',
               plan='',portfolio='',reverse='',collateral='',physical='',production='',
               history='',budget='',anchor='',equal_feed='',evidence='')
    if failure=='accepted':
        require(x is not None and u is not None,'Accepted source needs both signed arrays')
        failure = None
    if failure or x is None or u is None:
        label = str(failure or 'missing_pair')
        row.update(outcome=label if label in MISSING+FAILURES else 'other_failure',detail=label)
        return row
    production,budget = modules()
    try:
        r = reverse.reconstruct(t,x,u)
        c = collateral.independent(t,x,u,r)
        p = production.independent(t,x,u,r)
        b = budget.independent(t,x,u,r)
        old = prior(t,x,u)
        if source==495:
            old['one_sided'] = reverse.parent.necessary(t,x,u)
        row['support'] = sha256(x.tobytes()+u.tobytes()).hexdigest()
        row['evidence'] = json.dumps(dict(reverse=r,collateral=c,production=p,budget=b,prior=old),
                                     sort_keys=True,allow_nan=False,default=lambda v:v.item())
        if source==495 and (old['peak']>closure.K['required'] or not solve.good_prior(old['one_sided'])):
            row.update(outcome='prior_not_closed',detail='original projected conditions')
            return row
        row.update(plan=int(old['plan']>reverse.EPS),
                   portfolio=int(max(old['portfolio'],old['excess'])>reverse.EPS),
                   reverse=r['status'],production=p['status'],history=p['history_status'],
                   anchor=p['anchor_status'],equal_feed=p['equal_feed_status'])
        if r['status']=='compatible':
            row.update(collateral=c['status'],physical=c['physical_status'],budget=b['status'])
    except (ArithmeticError,ValueError,RuntimeError,RuntimeWarning,IndexError,KeyError,TypeError,
            AssertionError,AttributeError,np.linalg.LinAlgError) as exc:
        row.update(outcome='audit_error',detail=f'{type(exc).__name__}: {exc}')
    return row


def counts(values,allowed):
    result = Counter(values)
    require(set(result)<=set(allowed),'Unknown disclosure category')
    return {key:result[key] for key in allowed}


def summary(table):
    """Only counts from fixed categories leave the private archive."""
    complete = [r for r in table if r['outcome']=='complete']
    prior_failed = [r for r in complete if int(r['plan']) or int(r['portfolio'])]
    status = {k:counts((r[k] or 'not_tested' for r in complete),STATES) for k in STAGES}
    reason = {k:Counter() for k in STAGES[:6]}
    for r in complete:
        e = json.loads(r['evidence'])
        for key,group,prefix in [('reverse','reverse',''),('collateral','collateral',''),
                                 ('physical','collateral','physical_'),('production','production',''),
                                 ('history','production','history_'),('budget','budget','')]:
            if r[key]:
                require(e[group][prefix+'status']==r[key],'Stored outcome agrees with calculation')
                why = e[group][prefix+'reason']
                reason[key][why if why in WHY else 'other'] += 1

    def incremental(items):
        # The projection tests below do not assume a common witness exists.
        base = [r for r in items if r['reverse']=='compatible']
        both = [r for r in base if r['collateral']==r['production']=='compatible']
        triple = [r for r in both if r['budget']=='compatible']
        return dict(n=len(items),reverse_compatible=len(base),
                    collateral_excluded=sum(r['collateral']=='contradicted' for r in base),
                    production_excluded=sum(r['production']=='contradicted' for r in base),
                    overlap=sum(r['collateral']==r['production']=='contradicted' for r in base),
                    either_excluded=sum('contradicted' in (r['collateral'],r['production']) for r in base),
                    both_compatible=len(both),
                    budget_excluded=sum(r['budget']=='contradicted' for r in base),
                    budget_added=sum(r['budget']=='contradicted' for r in both),
                    any_excluded=sum('contradicted' in (r['collateral'],r['production'],r['budget']) for r in base),
                    three_compatible=len(triple),
                    physical_or_history_added=sum('contradicted' in (r['physical'],r['history']) for r in triple))

    return dict(n=len(table),outcomes=counts((r['outcome'] for r in table),('complete',*MISSING,*FAILURES)),
                plan_excluded=sum(int(r['plan']) for r in complete),
                portfolio_excluded=sum(int(r['portfolio']) for r in complete),
                status=status,reasons={k:dict(v) for k,v in reason.items()},
                all_signed=incremental(complete),prior_failed=incremental(prior_failed),
                prior_compatible=incremental([r for r in complete if not int(r['plan']) and not int(r['portfolio'])]))


def run(source,version,entries,dest,*,designs=None,inputs=()):
    """Write one private replica. No missing month may be silently omitted."""
    require(source in (489,495) and version in ('A','B'),'Registered source and replica')
    require(designs is None or tuple(designs)==DESIGNS,'All four designs required')
    data = {}
    groups = DESIGNS if callable(entries) else (None,)
    for group in groups:
        stream = entries(*group) if group else entries
        for item in stream:
            t,month = item[:2]
            key = (t.ix,t.mode,month)
            require(key in KEYS and key not in data and (not group or group==key[:2]),
                    'Unique opening per registered rule')
            data[key] = inspect(source,*item)
    require(set(data)==set(KEYS) and len(KEYS)==104,'Explicit coverage including missing roots')
    inputs = tuple(inputs)
    paths = sources(inputs)
    stamp = fingerprints(paths)
    record = dict(source=source,version=version,sha256_lf=stamp,
                  inputs=[(ROOT/f).resolve().relative_to(ROOT).as_posix() for f in inputs])
    return finish(private_directory(Path(dest)),record,{'antecedents.csv':[data[k] for k in KEYS]})


def compare(dirA,dirB):
    """Verify current code, ordered designs, two source-specific replays and identical tables."""
    tables, logs = [],[]
    for version,directory in zip(('A','B'),(Path(dirA),Path(dirB)),strict=True):
        log = read(directory/'audit.json')
        require(log['version']==version and log['source'] in (489,495) and
                set(log['local_sha256'])=={'antecedents.csv'},'Independent A/B labels and signed source')
        path = directory/'antecedents.csv'
        require(log['local_sha256']['antecedents.csv']==digest(path),'Stale private candidate table')
        tables.append(rows(path))
        logs.append(log)
    a,b = logs
    stamp = fingerprints(sources(a['inputs']))
    require(a['source']==b['source'] and a['inputs']==b['inputs'] and
            a['sha256_lf']==b['sha256_lf']==stamp and
            a['local_sha256']==b['local_sha256'] and tables[0]==tables[1],'Matching A/B audit required')
    table = tables[0]
    require(tuple((int(r['ix']),r['mode'],r['month']) for r in table)==KEYS,'Ordered full coverage')
    groups = [dict(ix=i,mode=m,**summary([r for r in table if (int(r['ix']),r['mode'])==(i,m)]))
              for i,m in DESIGNS]
    return dict(source=a['source'],checks=[494,496,500,502],replicas_match=True,
                slack_collateral_only=True,results=groups,totals=summary(table),
                sha256_lf=stamp,local_sha256=a['local_sha256'])
