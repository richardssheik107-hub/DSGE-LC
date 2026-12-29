"""#783. Paired Wind quotes and physical display precision at fixed #781 means."""
from math import exp, fsum, log
from pathlib import Path

import numpy as np

from . import (dispatch_error_support as es, dispatch_opening_scale as scale,
               dispatch_quote_release as qr, dispatch_round_inputs as rnd)
from .record import read, require


FILES = list(dict.fromkeys([*es.FILES, es.PUBLIC, *qr.FILES, qr.PUBLIC,
                            *scale.FILES, scale.PUBLIC, Path(__file__).resolve()]))
DATES = tuple(map(es.month, es.DAYS))
FOCUS = '2025-06'
CONDITIONS = ('published', 'any', 'every', 'lower', 'upper', 'neutral')


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=1.e-11)


def hit(a, lower, upper, band):
    """Possible sign under positive scaling. The frozen model has no zero errors."""
    require(np.all(a != 0) and np.all(lower <= upper) and band in (0., es.BAND),
            'Nonzero innovations and ordered interval')
    return np.where(a > 0, upper + band > 0, lower - band < 0)


def paired(x, base, alternate):
    close(x, base)
    require(np.array_equal(base[:, 1:3], alternate[:, 1:3]), 'Fixed quantities')
    y = x.copy()
    y[:, [0, 3]] = alternate[:, [0, 3]]
    # #657 independently checks both bars, including the pre-gap predecessor.
    basis_move = y[:, 3] - x[:, 3]
    adjacent = np.diff(DATES) == 1
    close((y[1:, 0] - x[1:, 0])[adjacent], -np.diff(basis_move)[adjacent])
    return y


def bounds(steel, actual, means):
    """Each log growth uses both printed half-steps, checked against #762 pairs."""
    lo = actual - means
    hi = lo.copy()
    for i, d in enumerate(es.DAYS):
        for c, (a, h, b, k) in zip((1, 2), np.array(steel[d]).reshape(2, 4), strict=True):
            require(a > h > 0 and b > k > 0, 'Positive physical interval')
            close(log(b/a), actual[i, c])
            lo[i, c] = log((b-k)/(a+h)) - means[i, c]
            hi[i, c] = log((b+k)/(a-h)) - means[i, c]
    for i, d in enumerate(es.DAYS):
        if d in scale.DAYS:
            _, left, right = scale.pair.one.stock.bounds.box(steel[d], steel[es.DAYS[i+1]])
            for a, b, c in ((0, 1, 1), (2, 3, 2), (1, 4, 1), (3, 5, 2)):
                j = i + int(b >= 4)
                close(log(left[b]/right[a]) - means[j, c], lo[j, c])
                close(log(right[b]/left[a]) - means[j, c], hi[j, c])
    return lo, hi


def witnesses(row, mean):
    """Sets of common May/June levels for both extremes and a zero June output error."""
    a, h, b, k = row[:4]
    r = exp(mean)
    left, right = max(a-h, (b-k)/r), min(a+h, (b+k)/r)
    require(left <= right, 'A neutral output error must have a physical witness')
    mid = .5*(left+right)
    return dict(lower=(a+h, b-k), upper=(a-h, b+k), neutral=(mid, mid*r))


def common_errors(steel, means, errors):
    """Change each level once, use it again next month, and leave all inventories fixed."""
    index = es.DAYS.index(FOCUS)
    prior = rnd._previous(FOCUS)
    paths = {}
    choices = witnesses(steel[FOCUS], means[index, 1])
    for name, (old, new) in choices.items():
        path = errors.copy()
        changed = {prior: old, FOCUS: new}
        for i, d in enumerate(es.DAYS):
            a, h, b, k = steel[d][:4]
            q0, q1 = changed.get(rnd._previous(d), a), changed.get(d, b)
            require(a-h <= q0 <= a+h and b-k <= q1 <= b+k, 'One physical level per month')
            path[i, 1] = log(q1/q0) - means[i, 1]
        paths[name] = path
    close(paths['neutral'][index, 1], 0.)
    return paths


def summarize(events):
    report, _ = es.summarize(events, DATES)
    return dict(months=report['months'], addresses=report['matching_rows'],
                shared=report['calendar']['maximum'])


def evaluate(steel, model, means, actual, limits, raw, mode, band, tag):
    events = {k: [] for k in CONDITIONS}
    rows = {}
    errors = actual - means
    joint = common_errors(steel, means, errors)
    for i, d in enumerate(es.DAYS):
        z = model[i]
        center = errors[i]
        lo, hi = (r[i].copy() for r in limits)
        for j in (0, 3):
            lo[j] = hi[j] = center[j]
        require(np.all(lo <= center) and np.all(center <= hi), 'Published vector inside box')
        current = hit(z, center, center, band)
        any_hit = hit(z, lo, hi, band)
        every = hit(z, lo, lo, band) & hit(z, hi, hi, band)
        require(np.all(every <= current) and np.all(current <= any_hit), 'Nested support')
        orig = np.array(raw['rows'][d][mode]['matches'], bool)
        if tag == 'base':
            require(np.array_equal(current, orig), 'Original #781 address masks')
        masks = dict(published=current.all(1), any=any_hit.all(1), every=every.all(1))
        for name, path in joint.items():
            masks[name] = hit(z, path[i], path[i], band).all(1)
            require(np.all(masks['every'] <= masks[name]) and np.all(masks[name] <= masks['any']),
                    'Common physical witness within address bounds')
        # This is a finite certificate only for the observed data. If other months
        # become ambiguous, three common levels no longer establish the sharp range.
        if not band or d != FOCUS:
            require(np.array_equal(masks['any'], masks['every']), 'No other variable address')
        else:
            close(joint['lower'][i, 1], lo[1])
            close(joint['upper'][i, 1], hi[1])
            require(lo[1] < -band < band < hi[1] and
                    np.array_equal(any_hit[:, [0, 2, 3]], every[:, [0, 2, 3]]) and
                    np.array_equal(masks['any'], masks['neutral']) and
                    np.array_equal(masks['any'], masks['lower'] | masks['upper']) and
                    not (masks['lower'] & masks['upper']).any(), 'Only June output matters')
        for k, v in masks.items():
            events[k].append(v)
        rows[d] = dict(error=center.tolist(), low=lo.tolist(), high=hi.tolist(),
                       rounding_axis=np.flatnonzero((every != any_hit).any(0)).tolist(),
                       wind_axis=np.flatnonzero((orig != current).any(0)).tolist(),
                       axis_ignored=[int(np.delete(current, j, 1).all(1).sum()) for j in range(4)],
                       selected={k: np.flatnonzero(v).tolist() for k, v in masks.items()})
    return {k: summarize(v) for k, v in events.items()}, rows


def calculate(study, lab, edition):
    """Return aggregates and private address evidence without writing either."""
    source = read(es.PUBLIC)
    es.verify(source)
    qr.verify(read(qr.PUBLIC))
    require(qr.data.DATES == es.DAYS == scale.pair.data.CALENDAR and
            tuple(d for d, gap in zip(es.DAYS, np.diff(DATES)) if gap == 1) == scale.DAYS,
            'Same 22 targets and 20 natural pairs')
    p = es.forecast.load(Path(study), edition)
    base, alt, _ = qr.data.load(Path(study)/'交付与存量_20261226', edition)
    steel = rnd.levels(Path(study), edition, es.DAYS)
    raw = read(Path(lab)/'support781'/f'details{edition}.json')
    require(es.canonical(raw) == source['private_sha'] and p['sha256'] == raw['input_sha256'],
            'Signed #733 input and #781 details')
    x = p['actual']
    wind = paired(x, base, alt)
    means = np.array([[fsum(c)/len(c) for c in a.T] for a in p['branches']])
    close(means, p['mean'])
    model = [a-v for a, v in zip(p['branches'], means, strict=True)]
    for i, d in enumerate(es.DAYS):
        old = raw['rows'][d]
        close(means[i], old['center'])
        close(x[i]-means[i], old['target_error'])
        require(np.array_equal(np.sign(model[i]), old['model_signs']), 'Address identity')
    limits = bounds(steel, x, means)
    public, private = {}, dict(rows={}, source=source['private_sha'])
    for mode, band in zip(es.MODES, (0., es.BAND), strict=True):
        report = public[mode] = {}
        detail = private['rows'][mode] = {}
        for tag, actual in [('base', x), ('wind', wind)]:
            report[tag], detail[tag] = evaluate(steel, model, means, actual, limits, raw, mode, band, tag)
        ref = source['modes'][mode]['subsets']['+'.join(es.AXES)]
        require(report['base']['published'] == dict(months=ref['months'], addresses=ref['matching_rows'],
                                                    shared=ref['calendar']['maximum']), 'Original support')
        private[mode+'_dates'] = [d for d in es.DAYS if not detail['base'][d]['selected']['published']]
        report['rounding_changes'] = [sum(j in r['rounding_axis'] for r in detail['base'].values())
                                      for j in range(4)]
        report['wind_changes'] = [sum(j in r['wind_axis'] for r in detail['wind'].values())
                                  for j in range(4)]
        report['changed_joint_wind'] = sum(len(set(detail['base'][d]['selected']['published']) ^
                                               set(detail['wind'][d]['selected']['published']))
                                           for d in es.DAYS)
        require(all(detail['base'][d]['selected'] == detail['wind'][d]['selected'] and
                    detail['base'][d]['rounding_axis'] == detail['wind'][d]['rounding_axis']
                    for d in es.DAYS), 'Paired quote replacement at every precision case')
    return public, private
