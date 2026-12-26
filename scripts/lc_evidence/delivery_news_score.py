"""#492. Compare complete dated first-innovation trees with fixed first decisions."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_arrival_verify as arrival
from . import delivery_market as market
from .record import ROOT, finish, fingerprints, private_directory, require


DOC = ROOT / 'references/lc_evidence_delivery_news_score_20261226.json'
REFERENCE = market.read(DOC)
FILES = list(dict.fromkeys([*market.FILES, *arrival.FILES, DOC, Path(__file__).resolve()]))
BOOK, TAIL, REPORT = market.b, market.e, market.rep
DELAYED = '2026-03'
DEPTH = 4
SCOPES = {'book': ('primary', 'steel'), 'tail': ('steel',)}


@dataclass(frozen=True)
class Branches:
    raw: np.ndarray
    surprise: np.ndarray
    plan: np.ndarray
    basis: np.ndarray
    cover: np.ndarray
    own: np.ndarray
    free: np.ndarray
    multiplicity: int


def shape(date, news):
    depth = int(news) + int(date == DELAYED)
    return 8**depth, 2**(depth + 1)


def inspect(rows, date, news):
    """The signed arrival export indexes root pairs explicitly. Never infer missing parents."""
    parents, multiplicity = shape(date, news)
    require([(int(row['parent']), int(row['branch'])) for row in rows]
            == list(product(range(parents), range(8))), 'Incomplete or misordered date support')
    if news:
        width = 8 if date == DELAYED else 1
        require(all(row['date'] == date and int(row['layer']) == int(date == DELAYED) and
                    int(row['root_pair']) == int(row['parent']) // width for row in rows),
                'First-innovation pair identity')

    def column(key):
        values = np.array([float(r[key]) for r in rows]).reshape(parents, 8)
        require(np.isfinite(values).all(), 'Finite equilibrium branch')
        return values

    levels = {k: column(k) for k in ('p_spot', 'p_forward', 'p_q', 'p_planned', 'p_physical',
                                     'c_spot', 'c_forward', 'c_q', 'c_physical')}
    require(all((v > 0.).all() for v in levels.values()), 'Positive prices, quantity and physical stock')
    require(all(np.array_equal(v, np.broadcast_to(v[:, :1], v.shape))
                for k, v in levels.items() if k.startswith('p_')), 'Each parent has one inherited state')

    def log(numerator, denominator):
        return np.log(levels[numerator] / levels[denominator])

    raw = np.stack([log('c_spot', 'p_spot'), log('c_q', 'p_q'),
                    log('c_physical', 'p_physical'), log('c_forward', 'c_spot')], axis=2)
    surprise = raw.copy()
    surprise[:, :, 0] = log('c_spot', 'p_forward')
    surprise[:, :, 1] = log('c_q', 'p_planned')
    plan = log('p_planned', 'p_q')[:, 0]
    basis = log('p_forward', 'p_spot')[:, 0]
    require(np.allclose(raw[:, :, :2] - surprise[:, :, :2],
                        np.stack([basis, plan], axis=1)[:, None, :], atol=market.EPS, rtol=0.),
            'Previous basis and planned growth identities')
    free, earmarked, client = (column('c_'+k) for k in ('inv', 'earmarked', 'client'))
    stock = levels['c_physical']
    require(np.allclose(stock, free+earmarked+client, atol=REPORT.TOL, rtol=0.) and
            min(free.min(), earmarked.min(), client.min()) >= -BOOK.K['raw'],
            'Branch physical stock and custody')
    return Branches(raw, surprise, plan, basis, stock/levels['c_q'],
                    (free+earmarked)/levels['c_q'], free, multiplicity)


def probabilities(branches, observation, main):
    shape = branches.cover.shape
    plan_width, basis_width = market.dc.sc.m.P['sensitivity'][0]
    parent_log_mass = -.5 * np.square((branches.plan-observation['g'])/plan_width)
    if main:
        signal, width = observation['signal'], observation['sigma']
        require(np.isfinite(width) and width > 0., 'Positive pre-announcement quote width')
        parent_log_mass -= .5 * np.square((branches.basis-observation['prev'])/basis_width)
    prior_log = np.broadcast_to(parent_log_mass[:, None], shape)

    def normalize(log_mass):
        require(np.isfinite(log_mass).all(), 'Finite market log weights')
        mass = np.exp(log_mass-log_mass.max())
        return mass/mass.sum()

    weights = dict(raw=np.full(shape, 1./branches.cover.size), prior=normalize(prior_log))
    if main:
        likelihood = -.5 * np.square((branches.surprise[:, :, 0]-signal)/width)
        weights['kernel'] = normalize(prior_log+likelihood)
    return weights


def project(branches, observation, main):
    if main:
        base = np.array([observation['prev']+observation['signal'], observation['g'], 0., 0.])
    else:
        base = np.array([0., observation['g'], 0., 0.])
    forecast = dict(direct=base)
    zero = int((branches.free <= BOOK.K['raw']).sum())
    n = branches.free.size
    diagnostics = dict(low=float(branches.own.min()), high=float(branches.cover.max()),
                       free_zero=zero, n=n, full_zero=zero*branches.multiplicity,
                       full_n=n*branches.multiplicity)
    for method, weight in probabilities(branches, observation, main).items():
        mean = np.einsum('ij,ijk->k', weight, branches.raw)
        coverage = float(np.sum(weight*branches.cover))
        ess = float(1./np.square(weight).sum())
        expanded = np.repeat(weight.ravel()/branches.multiplicity, branches.multiplicity)
        require(abs(expanded.sum()-1.) < market.EPS and
                np.isclose(1./np.square(expanded).sum(), ess*branches.multiplicity, atol=market.EPS),
                'Twin expansion preserves conditional weight and effective support')
        if method == 'raw':
            forecast[method] = mean
            diagnostics.update(raw_cover=coverage, raw_ess=ess, raw_full_ess=ess*branches.multiplicity)
            continue
        adjusted = base.copy()
        adjusted[1:] += np.einsum('ij,ijk->k', weight, branches.surprise)[1:]
        forecast[method] = adjusted
        forecast['raw_'+method] = mean
        for label in (method, 'raw_'+method):
            diagnostics.update({label+'_coverage': coverage, label+'_ess': ess,
                                label+'_full_ess': ess*branches.multiplicity})
    return forecast, diagnostics


def line(rows, date, scope, observation, news):
    main = date in BOOK.DATES
    require((main and scope in SCOPES['book']) or (date in TAIL.DATES and scope == 'steel'),
            'Window and output definition')
    branches = inspect(rows, date, news)
    prediction, receipt = project(branches, observation, main)
    selected = [0, 1, 2, 3] if main else [1, 2]
    target = np.array([observation.get('spot', 0.), observation[scope], observation['stock'],
                       observation.get('basis', 0.)])
    y = np.r_[target, observation[scope]-observation['g']][[*selected, 4]]
    outcomes = np.concatenate([branches.raw[:, :, selected], branches.surprise[:, :, 1:2]], axis=2)
    low, high = outcomes.min(axis=(0,1)), outcomes.max(axis=(0,1))
    gap = np.maximum(0., np.maximum(low-y, y-high))
    require(np.isfinite(y).all() and np.isfinite(observation['cover']), 'Finite survey targets')
    return dict(target=target[selected], pred={k:v[selected] for k,v in prediction.items()},
                stock=observation['cover'], outside=gap > market.EPS, gap=gap, **receipt)


def contrast(y, old, new, dates):
    """Positive gain favors the second prediction at the same observations."""
    den = np.square(y).sum(axis=0)
    old_loss, new_loss = np.square(old-y), np.square(new-y)
    delta = old_loss-new_loss
    if len(dates) < 3 or (den <= market.EPS).any():
        return dict(n=len(dates), status='insufficient_months_or_variation')
    old_rel, new_rel = [np.sqrt(z.sum(axis=0)/den) for z in (old_loss, new_loss)]
    gain = np.sqrt(np.mean(np.square(old_rel)))-np.sqrt(np.mean(np.square(new_rel)))
    endpoints = sorted(set(dates)|{market.PRIOR[d] for d in dates})
    masks = np.array([[remove not in (d, market.PRIOR[d]) for d in dates] for remove in endpoints])
    sample_den = masks@np.square(y)
    informative = (sample_den > market.EPS).all(axis=1)
    linked = np.mean((masks[informative]@delta)/sample_den[informative], axis=1)
    wins = int((linked > market.EPS).sum())
    joint_wins = int((np.mean(delta/den, axis=1) > market.EPS).sum())
    robust = (gain > market.EPS and (delta.sum(axis=0) >= -market.EPS).all() and
              wins == len(endpoints))
    return dict(n=len(dates), joint_gain=round(float(gain),6),
                relative_gain=np.round(old_rel-new_rel,6).tolist(),
                component_wins=(delta > market.EPS).sum(axis=0).tolist(), joint_wins=joint_wins,
                linked_wins=wins, linked_total=len(endpoints), linked_informative=int(informative.sum()),
                robust=bool(robust))


def compare(old, new, dates, expected, keys):
    summary = dict(expected=expected, n=len(dates), complete=len(dates)==expected,
                   fixed=market.score(old, dates, keys), news=market.score(new, dates, keys))
    if not dates:
        return summary
    before, after = [np.stack([view[d]['outside'] for d in dates]) for view in (old,new)]
    summary['support'] = dict(keys=[*keys,'plan_relative_output'],
                              newly_inside=(before & ~after).sum(axis=0).tolist(),
                              newly_outside=(~before & after).sum(axis=0).tolist(),
                              both_outside=(before & after).sum(axis=0).tolist())
    y = np.stack([old[d]['target'] for d in dates])
    require(np.array_equal(y,np.stack([new[d]['target'] for d in dates])), 'Shared actuals')
    source, model = [{k:np.stack([view[d]['pred'][k] for d in dates]) for k in view[dates[0]]['pred']}
                     for view in (old,new)]
    require(source.keys()==model.keys() and np.array_equal(source['direct'], model['direct']), 'Shared direct')
    methods = source.keys()-{'direct'}
    summary['comparisons'] = {method: dict(
        news_vs_fixed=contrast(y, source[method], model[method], dates),
        fixed_vs_direct=contrast(y, source['direct'], source[method], dates),
        news_vs_direct=contrast(y, source['direct'], model[method], dates)) for method in sorted(methods)}
    return summary


def neutral(base, version, policy):
    """Read the original certified four-period neutral decisions and preserve missing dates."""
    data, provenance = {}, {}
    for section, source in REPORT.SOURCES.items():
        suffix = '' if section == 'book' else '后段'
        archive = base/('交付树'+suffix+'A')
        folders = [base/('交付复核'+suffix+v) for v in 'AB']
        key = (*policy, DEPTH)
        identity = REPORT.replicas(*folders, key)
        receipt, (_, calendar, branches) = REPORT.record(folders['AB'.index(version)], archive, *key)
        require(receipt['scope']==section, 'Matched neutral section')
        buckets = defaultdict(list)
        for row in branches:
            if int(row['shift']) == 0:
                buckets[row['date']].append(row)
        status = {row['date']:row['status'] for row in calendar if int(row['shift']) == 0}
        require(set(status)==set(source.DATES) and
                set(buckets)=={d for d,v in status.items() if v=='accepted'}, 'Dated neutral outcomes')
        data.update(buckets)
        provenance[section] = dict(**identity,index=receipt['index'],branches=receipt['local_sha256']['branches.csv'])
    return data, provenance


def arrival_receipt(base, archive):
    if archive is None:
        return arrival.validate()
    cases = [arrival.compare(base, archive, policy, pair) for policy in arrival.keys() for pair in range(8)]
    fields = ('attempts','accepted_roots','accepted_dynamic_branches','dates','rows')
    totals = {field:sum(z[field] for z in cases) for field in fields}
    return arrival.validate(dict(id=489,sha256_lf=fingerprints(arrival.FILES),cases=cases,totals=totals))


def study_scores(observed, policies):
    working = set.intersection(*(set(o)&set(n) for o,n in policies.values()))
    result, ledger, windows = {}, [], REFERENCE['windows']
    for name, (fixed,new) in policies.items():
        sections = {}
        for section, scopes in SCOPES.items():
            names = [w for w in windows if (w=='extension')==(section=='tail')]
            data = {}
            for scope in scopes:
                views = {}
                for key, cases in [('fixed',fixed),('news',new)]:
                    views[key] = {}
                    for date in REPORT.SOURCES[section].DATES:
                        if date in cases:
                            point = line(cases[date], date, scope, observed[date], key=='news')
                            views[key][date] = point
                            ledger.extend(market.details(dict(policy=name,section=section,scope=scope,
                                                              variant=key),date,point))
                keys = market.TARGETS if section=='book' else market.TARGETS[1:3]
                for window in names:
                    full = market.WINDOWS[window]
                    available = [d for d in full if d in views['fixed'] and d in views['news']]
                    common = [d for d in full if d in working]
                    data[scope+'_'+window] = dict(
                        available=compare(views['fixed'], views['news'], available, windows[window], keys),
                        common=compare(views['fixed'], views['news'], common, windows[window], keys)
                               if available!=common else None)
            sections[section] = data
        result[name] = sections
    return result, ledger


def run(study, base, version, dest, archive=None):
    market.registration()
    require({key:len(dates) for key, dates in market.WINDOWS.items()}==REFERENCE['windows'], 'Registered dates')
    contract = arrival_receipt(base, archive)
    observed = market.panel(study, version)
    policies, sources, status = {}, {}, []
    for policy in arrival.keys():
        old, source = neutral(base, version, policy)
        matching = [z for z in contract['cases'] if (z['ix'],z['mode'])==policy]
        require(len(matching)==8 and len({x['setting'] for x in matching}|
                {v['actual_rule'] for v in source.values()})==1, 'Same verified decision rules')
        good, missing = arrival.observations(base, version, *policy, report=contract)
        dates = BOOK.DATES+TAIL.DATES
        require(set(good).isdisjoint(missing) and set(good)|set(missing)==set(dates) and
                all(0 < n <= shape(d, True)[0]*8 for d,n in missing.items()), 'All partial dates accounted for')
        name = REPORT.tag(*policy, DEPTH)
        policies[name] = old, good
        sources[name] = dict(neutral=source, first=matching)
        for date in dates:
            status.append(dict(policy=name,date=date,fixed=date in old,news=date in good,
                               missing_compressed=missing.get(date,0),
                               missing_expanded=missing.get(date,0)*shape(date,True)[1]))
    scores, ledger = study_scores(observed, policies)
    tables = {'status.csv':status}
    if ledger:
        tables['monthly.csv'] = ledger
    return finish(private_directory(dest), dict(id=REFERENCE['id'], depth=DEPTH, scores=scores,
                  sources=sources, sha256_lf=fingerprints(FILES)),tables)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','base','dest'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--version', choices=('A','B'), required=True)
    cli.add_argument('--archive', type=Path, help='Verify the private #489 A/B ledgers against this tree archive.')
    try:
        report = run(**vars(cli.parse_args()))
    except AssertionError:
        raise SystemExit('Upstream verification failed. Inspect the authorized inputs locally.') from None
    print('Verified private comparison for', len(report['scores']), 'policy rules')
