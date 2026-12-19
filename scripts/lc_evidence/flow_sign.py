"""Sharp stock, net inflow and use contributions on the common real-price calendar."""
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from . import joint_feed as jf, scale_cost as sc, flow_sign_lp as lp
from .record import (VERIFY, close, check_hashes, fingerprints, finish, mapped, months,
                     private_directory, read, require)

PLAN = lp.PLAN
FILES = list(dict.fromkeys([*jf.FILES, jf.OUT, *sc.FILES, lp.SCOPE,
                            Path(lp.__file__).resolve(), Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_flow_sign_20261220.json'
TOL = lp.TOL
TERMS = ('use', 'minus_net', 'inventory', 'timing', 'other')
TARGETS = ('nonstock', 'use')
GOALS = ('share', 'step', 'tonnes')


def inputs(base):
    parent = jf.validate(read(jf.OUT))
    labels, ledger, targets, profiles, quotes = jf.inputs(base)
    panel = mapped(sc.panel(base), 'month')
    require(labels == [PLAN['open'], *months(*PLAN['calendar'])]
            == months(PLAN['open'], PLAN['calendar'][1])
            and len(labels) == PLAN['changes']+2, 'Exact common stocks and flows')
    p = []
    for t, row in zip(labels[1:], ledger[1:], strict=True):
        r = panel[t]
        for key in ('book', 'case'):
            close(row[key], float(r[key+'_t']))
        close(row['net'], float(r['net_t']))
        require(float(r['monthly_spot'])>0 and float(r['cpi'])>0, 'No missing price or CPI')
        p.append(float(r['monthly_spot'])/float(r['cpi']))
    return parent, labels, ledger, targets, profiles, quotes, np.array(p)


def designs(data):
    parent, labels, ledger, targets, profiles, quotes, price = data
    conditions = jf.DIMS + jf.PRICE
    for args in product(*(jf.PLAN[k] for k in conditions)):
        item = dict(zip(conditions, args))
        strength, prod, trade, timing, measure, a, date, bond = args
        d, options = targets[strength]
        survey = 'previous_stock_t' if measure=='total' else 'previous_smelter_t'
        U = np.array([r[survey] for r in ledger])
        q = np.array([r[prod] for r in ledger[1:]])
        cutoffs = jf.screen(quotes[date], a, bond, labels)
        missing = np.array([True]+[quotes[date][t]['Fmax'] is None for t in labels[1:]])
        panel = lp.Panel(q, profiles[trade], d, options[timing], U, cutoffs>0, a)
        main = all(item[k]==v for k, v in jf.PLAN['primary'].items())
        if main:
            prior = next(x for x in parent['primary'] if x['intensity']==strength and x['bp']==0)
            require(prior['zeros']==int(sum(panel.pinned)) and prior['quotes']==int(sum(~missing)),
                    '32f price screen')
        yield item, main, panel, cutoffs, missing


def variants(p, cutoffs, missing, main):
    yield 'base', p, 1., None
    if not main:
        return
    yield 'price_free', replace(p, pinned=np.zeros_like(p.pinned)), 1., None
    yield 'no_missing', replace(p, pinned=missing|p.pinned), 1., None
    yield 'none', p, 0., None
    for bp in PLAN['extra_bp']:
        yield f'bp{bp}', replace(p, pinned=cutoffs>bp), 1., None
    for cap in PLAN['share_max']:
        yield f'cap{cap}', p, cap, None
    for step in PLAN['step_max']:
        yield f'step{step}', p, 1., step


def objectives(book, obs, idx, archive):
    """Univariate sharp limits. Every solve retains its own feasible path or counterproof."""
    result = {}
    e = np.eye(len(book.lo))
    def point(label, c):
        x = book.solve(c)
        archive.append(lp.certificate(idx, label, x))
        if not x['feasible']:
            return None
        witness = book.direct(x['x'], obs)
        return x['x'], witness, x['primal']
    initial = point('min_trade',e[-2])
    if initial is None:
        return None
    result['trade_min'] = initial[2]
    result['completion'] = obs.direct(book.data.load)
    for key in TERMS:
        effect = obs.slope @ book.effects[key]/obs.scale
        constant = book.constants[key]
        shift = 0. if np.isscalar(constant) else obs.direct(constant)
        for sign, end in [(1, 'lo'), (-1, 'hi')]:
            v = point(key+'_'+end, sign*effect)
            require(v is not None, 'Previously feasible set disappeared')
            direct = v[1][key]
            close(sign*v[2]*obs.scale+shift, direct, lp.COV_TOL)
            result[key+'_'+end] = direct
        require(result[key+'_lo'] <= result[key+'_hi']+lp.COV_TOL, 'Reversed bounds')
    return result


def threshold(p, full, omissions, target, goal, idx, archive):
    obs = [full, *omissions]
    book = lp.Book(p, (1,1), goal=goal, constraints=[(v, target) for v in obs])
    report = book.solve(np.eye(len(book.lo))[-1])
    archive.append(lp.certificate(idx, 'min_'+goal, report))
    if not report['feasible']:
        return None
    book.direct(report['x'], full)
    return float(report['primal']*book.radius)


def one_date(p, obs, j, idx, archive):
    restricted = replace(p, pinned=p.pinned|(np.arange(len(p.survey))!=j))
    book = lp.Book(restricted, (1., 1.))
    cost = -obs.slope@book.effects['inventory']/obs.scale
    r = book.solve(cost)
    archive.append(lp.certificate(idx, 'stock_only', r))
    if not r['feasible']:
        return None
    return book.direct(r['x'], obs)['inventory']


def diag(obs):
    return dict(cov=obs.cov, corr=obs.cov/obs.scale, ratio=obs.cov/obs.varq,
                scale=obs.scale, varq=obs.varq, n=int(obs.changes.sum()))


def price_info(labels, quotes):
    bag = {}
    for key, data in quotes.items():
        missing = [t for t in labels[1:] if data[t]['Fmax'] is None]
        bag[key] = dict(known=len(labels)-1-len(missing),
                        missing={t: data[t]['status'] for t in missing})
    return bag

def summary(main, rows, thresholds, singles, prices, moments, certs):
    keys = [k+'_'+end for k in TERMS for end in ('lo','hi')]
    grid = []
    for timing in jf.PLAN['timing']:
        for flow in PLAN['trade']:
            group = [r for r in rows if r['variant']=='base' and r['timing']==timing and r['flow']==flow]
            ok = [r for r in group if r['feasible']]
            def span(name):
                return [min(r[name] for r in ok), max(r[name] for r in ok)] if ok else None
            grid.append(dict(timing=timing, flow=flow, n=len(group), feasible=len(ok),
                             below_total=sum(r['inventory_hi'] < r['cov']-lp.COV_TOL for r in ok),
                             forced_nonzero=sum(r['inventory_lo'] > lp.COV_TOL or
                                                 r['inventory_hi'] < -lp.COV_TOL for r in ok),
                             use_positive=sum(r['use_lo']>lp.COV_TOL for r in ok),
                             limits={k: span(k) for k in ['trade_min',*keys]}))
    support = []
    for level in jf.PLAN['intensity']:
        one = [v for v in singles if v['intensity']==level]
        valid = [v for v in one if v['inventory_hi'] is not None]
        r = next(v for v in main if v['intensity']==level and v['variant']=='base' and v['flow']=='observed')
        def check(key, cut):
            eligible = [v for v in valid if v['inventory_hi'] >= cut-lp.COV_TOL]
            return dict(target=key, cut=cut, count=len(eligible),
                        missing=sum(v['missing'] for v in eligible), opening=sum(v['open'] for v in eligible))
        support.append(dict(intensity=level, n=len(one), feasible=len(valid),
                            inventory_hi=max(v['inventory_hi'] for v in valid),
                            reach=[check('nonstock',r['cov']), check('use',r['cov']-r['minus_net_lo'])]))
    empty = [x for x in certs if not x['feasible']]
    return dict(joint=prices, demand_is_residual=True, coverage=grid, main=main,
                threshold=thresholds, single=support, macro=moments, n=len(rows),
                n_feasible=sum(x['feasible'] for x in rows), solves=len(certs), phase1=len(empty),
                min_separation=min((x['weak'] for x in empty), default=None),
                max_error=max(x['error'] for x in certs))


def compute(base):
    data = inputs(base)
    parent, labels, ledger, targets, profiles, quotes, price = data
    history, metrics, probes = [], {}, {}
    for prod in jf.PLAN['production']:
        q = np.array([r[prod] for r in ledger[1:]])
        full = lp.moment(q, price)
        omissions = [lp.moment(q, price, j) for j in range(PLAN['changes'])]
        probes[prod] = full, omissions
        metrics[prod] = dict(**diag(full), leave_one=[min(v.cov for v in omissions),
                                                     max(v.cov for v in omissions)])
        for month, probe in zip(labels[2:], omissions, strict=True):
            history.append(dict(production=prod, omit_change_to=month, **diag(probe)))
    rows, main, certs, limits, singles = [], [], [], [], []
    for item, primary, raw, cuts, missing in designs(data):
        full, omit = probes[item['production']]
        for variant, p, cap, step in variants(raw, cuts, missing, primary):
            prior = None
            if step is None:
                prior, _ = jf.bound(p.q, p.net, p.load, p.early,
                                    np.where(p.pinned, 0., cap*p.survey), p.survival)
            if primary and variant=='base':
                expected = next(x['restricted'] for x in parent['primary']
                                if x['intensity']==item['intensity'] and x['bp']==0)
                close(prior, expected, TOL)
            for flow, bounds in PLAN['trade'].items():
                idx = f'B{len(rows)+1}'
                book = lp.Book(p, bounds, cap=cap, step=step)
                result = objectives(book, full, idx, certs)
                feasible = result is not None
                if prior is not None:
                    require(feasible==(prior<=bounds[1]+TOL), 'Forward recursion vs LP feasibility')
                    if feasible:
                        close(result['trade_min'], max(prior, bounds[0]), TOL)
                blanks = dict(trade_min=None, completion=None)
                for k in TERMS:
                    blanks[k+'_lo'] = blanks[k+'_hi'] = None
                row = dict(id=idx, **item, variant=variant, flow=flow, feasible=feasible,
                           greedy=prior, **diag(full), **(result if feasible else blanks))
                rows.append(row)
                if primary:
                    main.append(row)
            if not primary:
                continue
            if variant in ('base', 'no_missing', 'price_free'):
                for mode, cuts in (('full', []), ('joint_deletion', omit)):
                    for target in TARGETS:
                        idx = f'T{len(limits)+1}'
                        vals = {goal: threshold(p, full, cuts, target, goal, idx, certs) for goal in GOALS}
                        require(len({x is None for x in vals.values()})==1, 'Target feasibility')
                        limits.append(dict(id=idx, intensity=item['intensity'], variant=variant, test=mode,
                                           target=target, **vals))
            if variant=='base':
                for j, label in enumerate(labels):
                    idx = f'S{len(singles)+1}'
                    best = one_date(p, full, j, idx, certs)
                    singles.append(dict(id=idx, intensity=item['intensity'], date=label, open=j==0,
                                        missing=bool(missing[j]), pinned=bool(p.pinned[j]), inventory_hi=best))
    joint = price_info(labels, quotes)
    out = summary(main, rows, limits, singles, joint, metrics, certs)
    return out, {'bounds.csv': rows, 'thresholds.csv': limits, 'single_date.csv': singles,
                 'certificate.csv':certs, 'omissions.csv':history}

def validate(rec):
    check_hashes(rec, FILES)
    require(rec['scope']==PLAN, 'Design')
    z = rec['summary']
    parent = jf.validate(read(jf.OUT))
    n = parent['variants']
    add = 3+len(PLAN['extra_bp'])+len(PLAN['share_max'])+len(PLAN['step_max'])
    flow = PLAN['trade']
    n_main = len(jf.PLAN['intensity'])
    require(z['n']==(n+add*n_main)*len(flow) and len(z['main'])==(add+1)*n_main*len(flow)
            and z['max_error']<=TOL and z['min_separation']>TOL and z['phase1']>0, 'LP coverage')
    for a in z['joint'].values():
        require(a['known']+len(a['missing'])==parent['months'], 'Quote support')
    for r in z['macro'].values():
        close(r['corr']*r['scale'],r['cov'],lp.COV_TOL)
        close(r['ratio']*r['varq'],r['cov'],lp.COV_TOL)
        require(r['n']==PLAN['changes'] and r['leave_one'][0]<=r['leave_one'][1], 'Adjacent changes')
    grid = z['coverage']
    require([(r['timing'],r['flow']) for r in grid]==list(product(jf.PLAN['timing'],flow)),
            'Cross scenarios')
    for r in grid:
        expected = next(k for k in parent['counts'] if k['timing']==r['timing'] and k['bp']==0)
        amount = expected['restricted_ok' if r['flow']=='closed' else 'trade_ok']
        require(r['n']==expected['n'] and r['feasible']==amount
                and all(0<=r[k]<=amount for k in ('below_total','forced_nonzero','use_positive')),
                '32f vs signed decomposition feasibility')
        for pair in r['limits'].values():
            require((pair is None and not amount) or (pair and amount and pair[0]<=pair[1]+TOL),
                    'Empty set vs finite limits')
    lookup = {(r['intensity'],r['variant'],r['flow']): r for r in z['main']}
    require(len(lookup)==len(z['main']), 'Duplicate primary variant')
    for (level,variant,kind),r in lookup.items():
        obs = z['macro']['book']
        require(all(r[k]==obs[k] for k in ('cov','scale','n','ratio','corr','varq'))
                and all(r[k]==v for k,v in jf.PLAN['primary'].items()), 'Primary prices and units')
        if not r['feasible']:
            require(r['trade_min'] is None and all(r[k+'_'+v] is None for k in TERMS for v in ('lo','hi')),
                    'Empty set has no estimates')
            continue
        require(flow[kind][0]-TOL <= r['trade_min'] <=flow[kind][1]+TOL, 'Net shape multiplier')
        for k in TERMS:
            require(r[k+'_lo']<=r[k+'_hi']+lp.COV_TOL, 'Ordered interval')
            wider = lookup[level,variant,'bounded']
            require(wider['feasible'] and wider[k+'_lo']<=r[k+'_lo']+lp.COV_TOL
                    and wider[k+'_hi']+lp.COV_TOL>=r[k+'_hi'], 'Nested trade bounds')
        for end in ('lo','hi'):
            if kind!='bounded':
                close(r['minus_net_'+end],r['minus_net_lo'],lp.COV_TOL)
                flip = 'hi' if end=='lo' else 'lo'
                close(r['use_'+end]+r['minus_net_lo']+r['inventory_'+flip],r['cov'],lp.COV_TOL)
            if variant in ('none','step0'):
                close(r['inventory_'+end],0.,lp.COV_TOL)
            if variant=='base':
                old = next(z for z in parent['primary'] if z['intensity']==level and z['bp']==0)
                close(r['greedy'],old['restricted'],TOL)
        require(r['completion']+r['timing_lo']+r['other_lo']<=r['use_lo']+lp.COV_TOL and
                r['completion']+r['timing_hi']+r['other_hi']>=r['use_hi']-lp.COV_TOL,
                'Use expansion bound')
    require(sum(v['feasible'] for v in z['coverage'])+
            sum(v['feasible'] for v in z['main'] if v['variant']!='base')==z['n_feasible'],
            'Full feasibility count')
    cuts = {(v['intensity'],v['variant'],v['test'],v['target']): v for v in z['threshold']}
    expected = set(product(jf.PLAN['intensity'], ('base','no_missing','price_free'),
                           ('full','joint_deletion'), TARGETS))
    require(set(cuts)==expected and len(cuts)==len(z['threshold']), 'Threshold designs')
    for (level,variant,test,key),v in cuts.items():
        require(len({v[g] is None for g in GOALS})==1, 'Threshold emptiness')
        if v['share'] is None:
            continue
        for comparison in [(variant,'full'),('price_free',test)]:
            lower = cuts[level,comparison[0],comparison[1],key]
            require(all(lower[k] is not None and -TOL<=lower[k]<=v[k]+TOL for k in GOALS),
                    'Nested minimum peak')
        require(v['step']<=v['share']+TOL and v['share']<=1.+TOL, 'Minimal share vs variation')
    single = z['single']
    require([r['intensity'] for r in single]==jf.PLAN['intensity'], 'Single-date support')
    for u in single:
        require(u['n']==PLAN['changes']+2 and 0<=u['feasible']<=u['n']
                and all(0<=r['opening']<=r['missing']<=r['count']<=u['feasible'] for r in u['reach']),
                'Single-date counts')
    problems = (z['n'] + z['n_feasible']*len(TERMS)*2 + len(cuts)*len(GOALS)+sum(r['n'] for r in single))
    failures = (z['n']-z['n_feasible'] + sum(x['share'] is None for x in cuts.values())*len(GOALS)
                + sum(r['n']-r['feasible'] for r in single))
    require(z['solves']==problems and z['phase1']==failures, 'All certificates retained')
    return z


def run(base, out):
    hashes = fingerprints(FILES)
    dst = private_directory(out)
    facts, local = compute(base)
    rec = dict(scope=PLAN, sha256_lf=hashes, summary=facts)
    validate(rec)
    return finish(dst, rec, local)


if __name__=='__main__':
    import argparse
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('--base',type=Path)
    cmd.add_argument('--out',type=Path)
    args = cmd.parse_args()
    require(bool(args.base)==bool(args.out), 'Both private directory arguments or neither')
    record = run(args.base,args.out) if args.base else read(OUT)
    facts = validate(record)
    print({k:facts[k] for k in ('n','n_feasible','solves','phase1','max_error','macro')})
