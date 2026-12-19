"""Separate pre-listing, post-listing maturity coverage, and endpoint effects after 36b."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import flow_sign as fs
from .record import (HERE, VERIFY, close, check_hashes, finish, fingerprints,
                     private_directory, read, require)

lp = fs.lp
SCOPE = HERE/'flow_sign_coverage_scope.json'
PLAN = read(SCOPE)
FILES = [*fs.FILES, fs.OUT, SCOPE, Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_flow_sign_coverage_20261220.json'


def coverage(base, data):
    _, dates, ledger, _, _, quotes, _ = data
    bars = fs.jf.market.carry.gfex(base/'第一阶段_产业依据与方程检验/研究复核', 'market.csv')
    launch = min(r['trade_date'] for r in bars)
    first = sorted(r['contract'] for r in bars if r['trade_date']==launch)
    require(launch==PLAN['start'] and first==PLAN['first'] and ledger[0]['previous']<launch,
            'Pre-listing stock is distinct from the maturity gap')
    result = {}
    for name, series in quotes.items():
        group = []
        for month in PLAN['months_without_pair']:
            record = series[month]
            day, target = record['day'], record['target']
            live = [r for r in bars if r['trade_date']==day and r['expiry_rule_proxy']>day]
            earliest = min(r['expiry_rule_proxy'] for r in live)
            require(launch<=day<target<earliest and record['status']=='no_pair'
                    and len(live)==record['n_live'], 'Both traded and no short-enough delivery')
            group.append(dict(month=month, day=day, target=target, n=len(live), earliest=earliest))
        require(series['2023-12']['lo']==first[0] and series['2023-12']['Fmax'] is not None,
                'Transition to a quoted horizon')
        result[name] = group
    return dict(open=ledger[0]['previous'], launch=launch, first=first, periods=result)


def subset(full, mask):
    """Recenter retained changes in place. No joining through deleted months."""
    p, y = full.p_change[mask], full.q_change[mask]
    require(mask.dtype==bool and len(p)>=2 and min(p.std(), y.std())>0, 'Window support')
    w = np.zeros_like(full.weight)
    w[mask] = (p-p.mean())/(len(p)-1)
    # Difference matrix is independent of which changes are retained.
    r = (w/full.logmean) @ np.diff(np.eye(len(mask)+1), axis=0)
    u = replace(full, changes=mask, weight=w, slope=r, cov=float(w@full.q_change),
                scale=float(p.std(ddof=1)*y.std(ddof=1)), varq=float(y.var(ddof=1)))
    close(u.cov, np.cov(p, y, ddof=1)[0, 1], lp.COV_TOL)
    return u


def groups(t, missing):
    idx = np.arange(len(t))
    opening = idx==0
    ending = idx==idx[-1]
    gap = missing & ~opening
    nov = np.array(t)=='2023-11'
    raw = dict(all=idx>=0, no_open=~opening, no_gap=~gap, no_both=~missing,
               no_end=~ending, no_endpoints=~(opening|ending), no_nov=~nov,
               only_open=opening, only_gap=gap)
    raw.update({'only_'+year: np.array([s[:4]==year for s in t]) for year in ('2023','2024','2025')})
    raw['only_nov'] = nov
    require(list(raw)==PLAN['stock_supports'], 'Order of designs')
    return raw


def windows(full, missing, labels):
    known = ~missing
    pair = known[1:-1] & known[2:]
    triple = pair & known[:-2]
    result = dict(full=full, both=subset(full, pair), triple=subset(full, triple))
    terms = full.weight*(full.q_change-full.q_change.mean())
    time = np.array([t[:4] for t in labels[2:]])
    annual = {str(year): dict(n=int(sum(time==year)), cov=float(terms[time==year].sum()))
              for year in sorted(set(time))}
    close(sum(g['cov'] for g in annual.values()), full.cov, lp.COV_TOL)
    return result, annual


def maximize(panel, obs, idx, certs):
    book = lp.Book(panel, (1., 1.))
    ans = book.solve(-obs.slope@book.effects['inventory']/obs.scale)
    certs.append(lp.certificate(idx, 'max_stock', ans))
    if not ans['feasible']:
        return None
    direct = book.direct(ans['x'],obs)
    close(direct['inventory'],-ans['primal']*obs.scale,lp.COV_TOL)
    return direct['inventory']


def minimize_gap(panel, obs, omitted, gap, target, measure, idx, certs):
    book = lp.Book(panel, (1., 1.), constraints=[(m,target) for m in [obs,*omitted]])
    n = len(panel.survey)
    R = float(max(panel.survey))
    S = np.eye(len(book.lo))[:n][gap]*panel.survey[gap,None]/R
    radius = np.eye(len(book.lo))[-1]
    if measure=='peak':
        book.A = np.vstack((book.A, S-radius))
        book.b = np.r_[book.b, np.zeros(len(S))]
        cost = radius
    else:
        require(measure=='sum', 'Gap diagnostic')
        cost = S.sum(axis=0)
    ans = book.solve(cost)
    certs.append(lp.certificate(idx, 'gap_'+measure, ans))
    if not ans['feasible']:
        return None
    book.direct(ans['x'], obs)
    values = (ans['x'][:n]*panel.survey)[gap]
    check = max(values) if measure=='peak' else sum(values)
    close(check/R, ans['primal'], lp.TOL)
    return float(check)


def reach(panel, probe, top):
    q = probe.cov
    d = q + probe.direct(panel.net)
    return dict(observed=q, joint=d,
                nonstock=top is not None and top>=q-lp.COV_TOL, use=top is not None and top>=d-lp.COV_TOL)


def study(data):
    _, labels, _, _, _, quotes, price = data
    archive, cases, specials, omitted, records, singles = [], [], [], [], [], []
    calendar = years = None
    for spec, primary, p, _, missing in fs.designs(data):
        if not primary:
            continue
        intensity = spec['intensity']
        full = lp.moment(p.q, price)
        supports = groups(labels, missing)
        probes, years = windows(full, missing, labels)
        calendar = {k:dict(**fs.diag(v), first=np.array(labels[2:])[v.changes][0].item(),
                           last=np.array(labels[2:])[v.changes][-1].item()) for k,v in probes.items()}
        deletions = [lp.moment(p.q, price, j) for j in range(len(full.changes))]
        for tag, allowed in supports.items():
            panel = replace(p, pinned=p.pinned|~allowed)
            for name, probe in probes.items():
                if name!='full' and tag!='all':
                    continue
                idx = f'C{len(cases)+1}'
                top = maximize(panel,probe,idx,archive)
                result = reach(panel,probe,top)
                cases.append(dict(id=idx, intensity=intensity, tag=tag, window=name,
                                  stock_hi=top, **result))
                for target in fs.TARGETS:
                    v = {goal:fs.threshold(panel,probe,[],target,goal,idx+'_'+target,archive)
                         for goal in fs.GOALS}
                    require(all((x is not None)==result[target] for x in v.values()),
                            'Maximum attainable vs target feasibility')
                    records.append(dict(id=idx, intensity=intensity, tag=tag, window=name,
                                        target=target, **v))
            if tag in ('all','no_open'):
                for target in fs.TARGETS:
                    for test,subset in [('full',[]),('joint_deletion',deletions)]:
                        idx = f'G{len(specials)+1}'
                        v = {kind:minimize_gap(panel,full,subset,supports['only_gap'],target,kind,idx,archive)
                             for kind in ('peak','sum')}
                        specials.append(dict(id=idx, intensity=intensity, tag=tag, test=test, target=target, **v))
            if tag=='no_both':
                for t, probe in zip(labels[2:], deletions, strict=True):
                    idx = f'D{len(omitted)+1}'
                    top = maximize(panel,probe,idx,archive)
                    omitted.append(dict(id=idx, intensity=intensity, omit=t, stock_hi=top,
                                        **reach(panel,probe,top)))
        for j,t in enumerate(labels):
            idx = f'E{len(singles)+1}'
            top = fs.one_date(p,full,j,idx,archive)
            singles.append(dict(id=idx, intensity=intensity, date=t, **reach(p,full,top)))
    levels = fs.jf.PLAN['intensity']
    cannot = {k:{g:[s['omit'] for s in omitted if s['intensity']==k and not s[g]]
                 for g in fs.TARGETS} for k in levels}
    can = {k:{g:[s['date'] for s in singles if s['intensity']==k and s[g]]
              for g in fs.TARGETS} for k in levels}
    out = dict(windows=calendar, years=years, cases=cases, thresholds=records,
               minimum_gap=specials, impossible_omission=cannot, single_reach=can, n=len(archive),
               empty=sum(not v['feasible'] for v in archive), max_error=max(v['error'] for v in archive),
               minimum_proof=min(v['weak'] for v in archive if not v['feasible']))
    return out, {'supports.csv':cases,'thresholds.csv':records,'gap.csv':specials,
                 'individual.csv':omitted,'single.csv':singles,'certificates.csv':archive}

def validate(rec):
    check_hashes(rec, FILES)
    parent = fs.validate(read(fs.OUT))
    require(rec['scope']==PLAN, 'Follow-up scope')
    z = rec['summary']
    delivery = z['delivery']
    require(delivery['open']<delivery['launch']==PLAN['start'] and delivery['first']==PLAN['first']
            and set(delivery['periods'])==set(parent['joint']), 'Listings')
    for name,rows in delivery['periods'].items():
        require([x['month'] for x in rows]==list(parent['joint'][name]['missing'])==PLAN['months_without_pair']
                and all(delivery['launch']<=x['day']<x['target']<x['earliest'] and x['n']>0 for x in rows),
                'No eligible front contract')
    require(sum(x['n'] for x in z['years'].values())==fs.PLAN['changes'], 'Annual partition')
    close(sum(x['cov'] for x in z['years'].values()), parent['macro']['book']['cov'], lp.COV_TOL)
    nos = [fs.PLAN['changes'], parent['joint']['survey']['known']-1, parent['joint']['survey']['known']-2]
    require([x['n'] for x in z['windows'].values()]==nos,'Changes vs levels')
    for k in ('scale','cov','corr','ratio','varq'):
        close(z['windows']['full'][k], parent['macro']['book'][k], lp.COV_TOL)
    cases = {(v['intensity'],v['tag'],v['window']):v for v in z['cases']}
    tests = {(v['intensity'],v['tag'],v['window'],v['target']):v for v in z['thresholds']}
    levels = fs.jf.PLAN['intensity']
    keys = [(level,tag,'full') for level in levels for tag in PLAN['stock_supports']]
    keys += [(level,'all',v) for level in levels for v in ('both','triple')]
    require(len(keys)==len(cases)==len(z['cases']) and set(cases)==set(keys)
            and len(tests)==len(z['thresholds'])==len(cases)*len(fs.TARGETS), 'Conditional supports')
    for key, s in cases.items():
        level, tag, window = key
        close(s['observed'],z['windows'][window]['cov'],lp.COV_TOL)
        for subject, cut in [('nonstock',s['observed']),('use',s['joint'])]:
            t = tests[key+(subject,)]
            require(s[subject]==(s['stock_hi'] is not None and s['stock_hi']>=cut-lp.COV_TOL)
                    and all((t[k] is not None)==s[subject] for k in fs.GOALS),'Target consistency')
            if s[subject]:
                require(0<=t['step']<=t['share']+lp.TOL<=1+2*lp.TOL and t['tonnes']>=0,
                        'Nonnegative thresholds')
            if window=='full' and tag in ('all','no_both'):
                v = 'base' if tag=='all' else 'no_missing'
                old = next(r for r in parent['threshold'] if r['intensity']==level and r['variant']==v
                           and r['test']=='full' and r['target']==subject)
                for k in fs.GOALS:
                    if old[k] is None:
                        require(t[k] is None,'Old threshold infeasibility')
                    else:
                        close(t[k],old[k],lp.TOL)
    idx = {(t['intensity'],t['tag'],t['target'],t['test']):t for t in z['minimum_gap']}
    require(len(idx)==len(z['minimum_gap'])==len(levels)*8, 'Minimum peak and mass')
    for key,g in idx.items():
        level,tag,target,test = key
        require(0<=g['peak']<=g['sum']+lp.TOL and g['sum']<=5*g['peak']+lp.TOL,
                'Five-date support')
        if test=='full':
            fixed = 'no_both' if tag=='no_open' else 'no_gap'
            require((g['peak']<=lp.TOL)==cases[level,fixed,'full'][target], 'Gap treatment')
        else:
            other = idx[level,tag,target,'full']
            require(g['sum']+lp.TOL>=other['sum'] and g['peak']+lp.TOL>=other['peak'], 'Joint deletion')
    for level in levels:
        old = next(v for v in parent['single'] if v['intensity']==level)
        for r in old['reach']:
            dates = z['single_reach'][level][r['target']]
            require(r['count']==len(dates) and len(set(dates))==len(dates)
                    and ('2023-11' in dates)==cases[level,'only_nov','full'][r['target']], 'Single support')
            extra = z['impossible_omission'][level][r['target']]
            require(set(extra).issubset(fs.months('2023-08', '2025-08')) and len(set(extra))==len(extra),
                    'Deletion identifiers')
    count = len(cases)+len(tests)*len(fs.GOALS)+len(idx)*2+len(levels)*(fs.PLAN['changes']*2+2)
    require(z['n']==count and z['max_error']<=lp.TOL and z['minimum_proof']>lp.TOL
            and z['empty']==sum(t['share'] is None for t in tests.values())*len(fs.GOALS),
            'Complete primal and separating proofs')
    return z


def run(base, out):
    sig = fingerprints(FILES)
    fs.validate(read(fs.OUT))
    data = fs.inputs(base)
    delivery = coverage(base, data)
    z, tables = study(data)
    z['delivery'] = delivery
    rec = dict(scope=PLAN, sha256_lf=sig, summary=z)
    validate(rec)
    return finish(private_directory(out), rec, tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    require(bool(args.base)==bool(args.out), 'Both private directory arguments or neither')
    record = run(args.base,args.out) if args.base else read(OUT)
    facts = validate(record)
    print({k:facts[k] for k in ('n','empty','max_error','windows','single_reach')})
