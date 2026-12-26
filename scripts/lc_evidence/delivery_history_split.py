"""#543. Same-path price and output error accounting on a complete #532 window."""
from pathlib import Path

import numpy as np

from . import delivery_history_report as report
from .record import ROOT, check_hashes, digest, fingerprints, read, require

src, market = report.src, report.results
REG = ROOT / 'references/lc_evidence_delivery_history_split_20261226.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*report.FILES, REG, Path(__file__).resolve()]))
signs = market.seq.signs


def close(a, b):
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.max(np.abs(a-b)) <= PLAN['identity_tolerance'], 'Same-path accounting identity')


def split(parent, child, planned, inherited, changes):
    """Columns follow #510. Inherited state columns are prior Q, F and plan."""
    n = len(parent)
    require(n in (8, 64) and parent.shape == (n, 4) and child.shape == changes.shape == (8*n, 4)
            and planned.shape == (n,) and all(np.isfinite(y).all() and (y > 0).all()
                                              for y in (parent, child, planned, inherited)),
            'Positive finite dated levels and complete branch counts')
    p = np.repeat(parent, 8, axis=0)
    plan = np.repeat(planned, 8)
    close(inherited, np.column_stack((p[:, 1], p[:, 3], plan)))
    terms = np.column_stack((np.log(p[:, 3]/p[:, 0]), np.log(child[:, 0]/p[:, 3]),
                             np.log(plan/p[:, 1]), np.log(child[:, 1]/plan)))
    close(terms[:, ::2]+terms[:, 1::2], changes[:, :2])
    close(np.log(child[:, 2]/p[:, 2]), changes[:, 2])
    close(np.log(child[:, 3]/child[:, 0]), changes[:, 3])
    return terms.mean(0)


def measure_tree(t, x, v, month, targets, amount, denom, series):
    y = market.levels(t, x, v, amount, denom, min(targets.values())-1, max(targets.values()))
    result = {}
    for date, j in targets.items():
        changes, = market.transitions(y, j, 1)
        require(market.measure(changes, month, j) == series[date], 'Reproduce #538 market receipt')
        planned = t.allocation(x[j-1], v[j-1])['planned']
        result[date] = split(y[j-1], y[j], planned, x[j][:, [4, 16, 17]], changes)
    return result


def counts(values):
    s = signs(values)
    return dict(down=int((s < 0).sum()), flat=int((s == 0).sum()), up=int((s > 0).sum()))


def hits(model, observed):
    return int((signs(model) == signs(observed)).sum())


def directions(model, observed):
    return dict(model=counts(model), observed=counts(observed), hits=hits(model, observed),
                opposite=int((signs(model)*signs(observed) < 0).sum()))


def opposite(pair):
    return int((np.prod(signs(pair), axis=1) < 0).sum())


def diagnose(model, observed, total, actual):
    """Error ordering compares magnitudes. Opposite terms exclude dead-band ties."""
    close(model.sum(1), total)
    close(observed.sum(1), actual)
    error = model-observed
    close(error.sum(1), total-actual)
    gap = np.abs(error[:, 0])-np.abs(error[:, 1])
    first, second = np.sqrt(np.mean(np.square(error), axis=0))
    replaced = observed[:, 0]+model[:, 1]
    close(replaced-actual, error[:, 1])
    return dict(first=directions(model[:, 0], observed[:, 0]),
                second=directions(model[:, 1], observed[:, 1]),
                total=directions(total, actual),
                model_opposite=opposite(model), observed_opposite=opposite(observed),
                error_opposite=opposite(error), first_minus_second_abs_error=counts(gap),
                first_minus_second_rmse={-1:'negative', 0:'zero', 1:'positive'}[int(signs(first-second))],
                observed_first_hits=hits(replaced, actual))


def summary(terms, model, panel):
    dates = market.seq.DAYS
    series, coverage = model['series'], model['coverage']
    missing = coverage['missing']
    require(set(terms) == set(series) == set(dates)-set(missing) and set(missing) <= set(dates)
            and coverage['expected'] == len(dates) == PLAN['window'] and coverage['n'] == len(terms),
            'Original window with every failure retained')
    out = dict(expected=len(dates), covered=len(terms), missing=len(missing), diagnostics=None)
    if missing:
        return out
    m = np.array([series[d]['mean'] for d in dates])
    y = market.observed(panel, dates, 'steel')
    a = np.array([terms[d] for d in dates])
    require(a.shape == y.shape == m.shape == (len(dates), 4), 'Complete measured axes')
    b = np.array([[panel[d]['prev'], panel[d]['spot']-panel[d]['prev'],
                   panel[d]['g'], panel[d]['steel']-panel[d]['g']] for d in dates])
    original = model['monthly']['available']
    require(original['dates'] == list(dates) and original['n'] == len(dates)
            and market.directions(m, y) == original['market']['steel']['forecast']['direction_hits'],
            'All original #538 mean direction counts')
    out['diagnostics'] = dict(spot=diagnose(a[:, :2], b[:, :2], m[:, 0], y[:, 0]),
                              output=diagnose(a[:, 2:], b[:, 2:], m[:, 1], y[:, 1]),
                              stock=directions(m[:, 2], y[:, 2]), premium=directions(m[:, 3], y[:, 3]))
    return out


def run(study, base, ix, mode, denom, edition):
    """Return counts only. Compare independent A and B results before use."""
    study, base = Path(study).resolve(), Path(base).resolve()
    require(PLAN['id'] == 543 and PLAN['dead_band'] == market.seq.DEAD == market.signs.DEAD
            and edition in ('A', 'B') and (ix, mode) in set(market.seq.r.keys())
            and denom in src.DENOMS and base.parent == study and not study.is_relative_to(ROOT),
            'Registered private policy, denominator and edition')
    stamp = fingerprints(FILES)
    archive, review, dest = (base/k for k in ('历史均衡532', '历史复验533', '同窗历史538'))
    folder, rev = (src.root_folder(p, ix, mode, denom) for p in (archive, review))
    original = report.compare(dest, ix, mode, denom)
    signed = report.replay.accepted(archive, review, ix, mode, denom)
    t, info, proof = src.initialize(study, base, ix, mode, edition)[:3]
    survey = report.previous.observations(study, base, edition)
    panel = market.observation_data(market.seq.market.panel(study, edition))
    index = read(folder/'index.json')
    require(original['source'] == digest(folder/'index.json') and original['verified'] == digest(rev/'index.json')
            and set(signed) == set(info) == set(survey) and len(signed) == PLAN['openings']
            and all(index[k] == v for k, v in proof.items()), 'Original trials, survey and model')
    scored = original['scored']
    check_hashes(scored, market.FILES)
    require((scored['id'], scored['policy'], scored['denominator']) == (535, f'i{ix}_{mode}', denom)
            and scored['market'] == panel and scored['values'] == list(market.FIELDS),
            'Same market panel and axes')
    model = scored['models']['532']
    missing = {m: 'independent_recheck' if status['covered'] else 'original'
               for m, (status, _, _) in signed.items() if not status['passed']}
    targets = market.calendar(info)
    require(original['missing'] == missing and set(original['details']) == set(info)-set(missing)
            and model['coverage']['missing'] == {d: dict(month=m, reason=missing[m])
                for m in missing for d in targets.get(m, {})}, 'No completion-based selection')
    terms = {}
    previous = t.origin
    for month in sorted(info, key=lambda k: (info[k]['amount'], k)):
        status, first, result = signed[month]
        item = info[month]
        amount = item['amount']
        key = dict(**proof, month=month, dates=item['dates'], amount=amount, previous=previous, denom=denom)
        report.replay.match(first, key, month)
        require(survey[month]['cover'] == amount, 'Fixed measurement')
        if first['passed']:
            previous = first['artifact']
        if not status['passed']:
            continue
        require(result['passed'] and not result['failed'] and result['cover'] == amount
                and result['denom'] == denom and result['scan']['branches'] == 74896,
                'Original independently checked tree')
        x, v = src.load(t, folder/month, first)
        require(report.previous.assess(t, x, v, survey[month], denom) == original['details'][month]['quantity'],
                'Reproduce #538 quantity measurement, regardless of its disposition')
        if month in targets:
            terms.update(measure_tree(t, x, v, month, targets[month], amount, denom, model['series']))
        del x, v
    out = summary(terms, model, panel)
    require(stamp == fingerprints(FILES), 'Unchanged source definitions')
    return out
