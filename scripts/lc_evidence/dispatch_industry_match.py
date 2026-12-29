"""#826. Score the signed #819 conditional spread and #825 calendar rules.

No new solution, rescaling or forecast information-set equivalence is assumed.
Only the first of the two return objects contains private observations.
"""
from datetime import date
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from . import dispatch_industry_finance as finance, dispatch_v2_calendar_book as book
from .record import ROOT, digest, mapped, read, require

REG = ROOT/'references/lc_evidence_dispatch_industry_match_20261229.json'
FILES = list(dict.fromkeys([*book.FILES, book.PUBLIC, *finance.FILES, finance.PUBLIC,
                            finance.basis.PUBLIC[0], REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_match.py']))
EPS = 1.e-10
MARKS = ('close', 'settle')
METRICS = ('mse', 'mae')
WINDOWS = dict(all_22=22, last_14=14, through_821=13, after_821=9)
COMMON = ('D', 'A', 'S', 'zero', 'expanding')
EXTRA = ('previous_scored_month', 'first_eight_mean', 'expanding_mean')
DATES = book.losses.DATES
FIRST = book.losses.FIRST


def _archives(lab, edition):
    require(edition in ('A', 'B') and EPS == book.EPS == finance.strip.EPS, 'Signed edition')
    reg = read(REG)
    require(reg['id'] == 826 and reg['after'] == [819, 825] and
            DATES == book.ref.DAYS and FIRST == 8, 'Original dates and scope')
    c, a, f = map(read, (book.PUBLIC, book.near.PUBLIC[1], finance.PUBLIC))
    book.verify(c)  # Includes the #818 public verification.
    finance.verify(f)
    home = finance.basis.folder(lab)
    folder = lab/'v2_816'
    obs = folder/'observation'
    cal = folder/'calendar'/f'{edition}.npz'
    address = obs/f'addresses{edition}.npz'
    targets = obs/f'targets{edition}.json'
    history = home/f'finance{edition}.json'
    require(read(cal.with_suffix('.json')) == c and read(obs/f'archive{edition}.json')[1] == a
            and read(home/f'strip{edition}.json') == f and digest(cal) == c['private']
            and digest(address) == a['addresses'] and digest(targets) == a['observations']
            and digest(history) == f['private'], 'Original local panels and public digests')
    observed, curves = read(targets), read(history)
    require(tuple(observed) == DATES and '2025-04' not in DATES, 'Unchanged gap')
    model = {}
    with np.load(cal, allow_pickle=False) as sample, np.load(address, allow_pickle=False) as prior:
        require(sample.files == ['book', *DATES], 'Exactly one market panel per month')
        for d in DATES:
            x = sample[d]
            n = book.near.N[d]
            require(x.shape == (n, len(book.rows.TARGET)) and np.isfinite(x).all(),
                    'All unique market addresses without duplication by root sign')
            z = dict(zip(book.rows.TARGET, x.T, strict=True))
            for key in ('P', 'F', 'H', 'log_strip'):
                np.testing.assert_allclose(z[key], prior[d+'_'+key], rtol=0., atol=EPS)
            np.testing.assert_allclose(z['log_strip'], np.log(z['H']/z['F']), rtol=0., atol=EPS)
            # The #817 output weights do not price the observed calendar spread.
            model[d] = float(z['log_strip'].mean())
    for mark in MARKS:
        q = book.losses.compare(list(model.values()), [r['quotes'][mark] for r in observed.values()])
        require(q == c['loss'][mark], 'Recover all #819 scores including descriptive leave-one mean')
    rebuilt, stats = finance.strip.evaluate(curves['levels'])
    require(rebuilt == curves and all(stats[k] == f[k] for k in stats),
            'Recover all #825 dates, rejections, predictions and comparisons')
    return model, observed, curves, a['inputs']['paired'], c['loss']


def _targets(levels, observed, paired):
    """Reassemble the signed #818 rows from the third-leg calendar's target bars."""
    table = mapped(levels, 'month')
    records = []
    for d in DATES:
        x = table[d]
        terms, legs = [], []
        for offset, leg in enumerate(x['legs'][:2], 1):
            month, code = book.near.legs._expiry(d, offset)
            expiry = table[month]['day']
            require(leg['code'] == code and leg['active'] and leg['in_range'], 'Original two codes')
            terms.append((date.fromisoformat(expiry)-date.fromisoformat(x['day'])).days)
            legs.append(dict(expiry=expiry, **{k:v for k,v in leg.items()
                                              if k not in ('active', 'missing')}))
        require(observed[d]['quotes']['bracket'] == (terms[0] <= 30 <= terms[1]),
                'Original maturity classification')
        records.append(dict(month=d, day=x['day'], terms=terms, legs=legs))
    require(book.ref.canonical(records) == paired, 'Exact #818 target legs and maturity dates')
    return table


def _align(model, observed, table, records, mark):
    by_target = mapped(records, 'target')
    data = []
    scored = np.array([observed[d]['quotes'][mark] for d in DATES])
    running = np.cumsum(scored)
    for i, d in enumerate(DATES):
        row = by_target[d]
        origin = row['origin']
        x, y = table[origin], table[d]
        old, new = x['legs'][1:], y['legs'][:2]
        require(book.near.legs._expiry(origin, 1)[0] == d and row['omitted'] == []
                and all(v['active'] and v['in_range'] for v in old+new)
                and [v['code'] for v in old] == [v['code'] for v in new]
                and len(old) == len(new) == 2, 'Same active codes one calendar month apart')
        actual = float(scored[i])
        p = dict(D=model[d], **row['prediction'])
        require(abs(row['actual']-actual) <= EPS and
                abs(finance.strip._spread(old, mark)-p['A']) <= EPS and
                abs(finance.strip._spread(x['legs'][:2], mark)-p['S']) <= EPS and
                abs(finance.strip._spread(new, mark)-actual) <= EPS,
                'Each leg and mark on the original tenth session')
        if i >= FIRST:
            p.update(previous_scored_month=float(scored[i-1]),
                     first_eight_mean=float(scored[:FIRST].mean()),
                     expanding_mean=float(running[i-1]/i))
        data.append(dict(target=d, origin=origin, day=y['day'], previous_day=x['day'],
                         codes=[v['code'] for v in new], addresses=book.near.N[d],
                         history=row['history'], prediction=p, actual=actual))
    require(data[FIRST]['target'] == '2025-05' and data[FIRST]['origin'] == '2025-04'
            and data[FIRST-1]['target'] == '2025-03', 'Scored predecessor differs from natural month')
    return data

def _mean(values):
    return fsum(values)/len(values)


def _omit(values):
    # Only remove a score. Neither history nor the next prediction is modified.
    return [_mean(values[:i]+values[i+1:]) for i in range(len(values))]


def _span(values):
    return [min(values), max(values)]


def _signs(pred, actual, base):
    def sign(x):
        return int(x > EPS)-int(x < -EPS)
    pairs = [sign(p-b)*sign(y-b) for p,y,b in zip(pred, actual, base, strict=True)]
    return dict(same=pairs.count(1), opposite=pairs.count(-1), flat=pairs.count(0))


def _contrast(d, a, y):
    r = [v-w for v,w in zip(d, a, strict=True)]
    u = [v-w for v,w in zip(y, a, strict=True)]
    mr, mu = _mean(r), _mean(u)
    r2 = _mean([v*v for v in r])
    twice = 2*_mean([v*w for v,w in zip(r, u, strict=True)])
    var = _mean([(v-mr)**2 for v in r])
    cov = 2*_mean([(v-mr)*(w-mu) for v,w in zip(r, u, strict=True)])
    bias, centered = mr**2-2*mr*mu, var-cov
    require(abs(r2-twice-bias-centered) <= EPS, 'Mean and centered extra losses')
    return dict(r2=r2, twice_ru=twice, mean_r=mr, mean_u=mu, var_r=var, twice_cov=cov,
                mean_bias=bias, centered=centered, extra_mse=r2-twice,
                size_exceeds_alignment=r2-twice > EPS)


def _panel(data, later=False):
    n = len(data)
    methods = COMMON + (EXTRA if later else ())
    actual = [v['actual'] for v in data]
    pred = {k:[v['prediction'][k] for v in data] for k in methods}
    require(n >= 2 and all(isfinite(v) for s in [actual, *pred.values()] for v in s),
            'Complete target-level rules and outcomes')
    result, loss = {}, {}
    for k, p in pred.items():
        absval = [abs(x-y) for x,y in zip(p, actual, strict=True)]
        loss[k] = dict(mae=absval, mse=[v*v for v in absval])
        result[k] = dict(mae=_mean(absval), mse=_mean(loss[k]['mse']),
                         direction=_signs(p, actual, [0.]*n), change=_signs(p, actual, pred['S']),
                         leave_one={key:_span(_omit(v)) for key,v in loss[k].items()})
    diff, influence = {}, {}
    for key in METRICS:
        diff[key] = result['D'][key]-result['A'][key]
        paired = [d-a for d,a in zip(loss['D'][key], loss['A'][key], strict=True)]
        deleted = _omit(paired)
        require(abs(_mean(paired)-diff[key]) <= EPS, 'Equal weighted paired error')
        influence[key] = dict(range=_span(deleted), failures=sum(v <= EPS for v in deleted))
    wins = all(diff[k] > EPS and not influence[k]['failures'] for k in METRICS)
    contrast = _contrast(pred['D'], pred['A'], actual)
    require(abs(contrast['extra_mse']-diff['mse']) <= EPS, 'Repricing identity')
    return dict(n=n, methods=result, contrast=contrast, difference=diff, leave_one=influence,
                A_over_D=wins)


def _windows(data, previous):
    require(tuple(r['target'] for r in data) == DATES, 'Fixed target order')
    blocks = dict(all_22=data, last_14=data[FIRST:],
                  through_821=[r for r in data if r['target'] <= '2025-09'],
                  after_821=[r for r in data if r['target'] > '2025-09'])
    require({k:len(v) for k,v in blocks.items()} == WINDOWS, 'Primary and contextual groups')
    panels = {k:_panel(v, k == 'last_14') for k,v in blocks.items()}
    for name in ('all_22', 'last_14'):
        match = dict(D='model', zero='flat')
        if name == 'last_14':
            match.update({k:k for k in EXTRA})
        for method, key in match.items():
            new = panels[name]['methods'][method]
            original = previous[name]['rules'][key]
            require(all(abs(new[k]-original[k]) <= EPS and
                        all(abs(x-y) <= EPS for x,y in zip(new['leave_one'][k],
                            original['leave_one'][k], strict=True)) for k in METRICS),
                    'Original #819 rules and fixed-prediction influence')
    return panels


def _decision(panels):
    return all(panels[m][k]['A_over_D'] for m in MARKS for k in ('all_22', 'last_14'))


def compute(lab, edition):
    """Return private paired rows and JSON-native aggregate diagnostics, without writing."""
    model, observed, curves, paired, original = _archives(Path(lab).resolve(), edition)
    long = read(finance.basis.PUBLIC[0])
    require(long['id'] == 821 and long['source']['coverage']['window'][-1] == '2025-09',
            'End of industrial history')
    table = _targets(curves['levels']['10'], observed, paired)
    detail, panels = {}, {}
    for mark in MARKS:
        data = _align(model, observed, table, curves['records']['10'][mark], mark)
        detail[mark] = data
        panels[mark] = _windows(data, original[mark])
    win = _decision(panels)
    coverage = dict(addresses=sum(book.near.N[d] for d in DATES), targets=len(DATES),
                    bracket=sum(r['quotes']['bracket'] for r in observed.values()),
                    same_codes=len(table.keys() & set(DATES)), omitted=0)
    require(coverage == dict(addresses=1856, targets=22, bracket=12, same_codes=22, omitted=0),
            'All registered dates and codes')
    return detail, dict(coverage=coverage, panels=panels, A_over_D=win, verdict='A' if win else 'mixed')
