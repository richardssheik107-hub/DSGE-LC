"""Post-inspection analysis of time aggregation. See weekly_link_scale_scope.json."""
from pathlib import Path

import numpy as np

from .record import HERE, close, months, read, require
from .weekly_link_inputs import DAY, PLAN, WEEK

SCOPE = HERE / 'weekly_link_scale_scope.json'
FILES = [SCOPE, Path(__file__).resolve()]
DESIGN = read(SCOPE)


def linked(a, b):
    r = float(np.corrcoef(a, b)[0, 1])
    require(np.isfinite(r), 'Finite directional correlation')
    return r


def direction(p, q):
    price = linked(p[:, 0], q[:, 1])
    volume = linked(q[:, 0], p[:, 1])
    return dict(n=len(p), price=price, volume=volume, gap=price-volume)


def omitted(p, q, groups):
    out = direction(p, q)
    groups = np.asarray(groups)
    dropped = []
    for key in np.unique(groups):
        mask = (groups != key).all(axis=1)
        require(mask.sum() >= 3, 'Omission support')
        dropped.append(direction(p[mask], q[mask]))
    for k in ['price', 'volume', 'gap']:
        values = [r[k] for r in dropped]
        out[k+'_range'] = [min(values), max(values)]
    return out


def split(level, weights, regular):
    # If the end weights sum to one, differences of weights sum to zero.
    # Summation by parts maps a difference of averages to consecutive changes.
    require(np.allclose(weights.sum(axis=1), 1) and np.all(level > 0), 'Monthly inputs')
    avg = weights @ level
    weekly_weight = -np.cumsum(np.diff(weights, axis=0), axis=1)[:, :-1]
    delta = np.diff(avg)
    factor = np.divide(np.diff(np.log(avg)), delta, out=1/avg[:-1], where=delta != 0)
    terms = weekly_weight*np.diff(level)*factor[:, None]
    parts = np.stack([terms[:, regular].sum(axis=1), terms[:, ~regular].sum(axis=1)], axis=1)
    require(np.allclose(parts.sum(axis=1), np.diff(np.log(avg)), rtol=0, atol=1.e-12),
            'Monthly change identity')
    return parts, terms


def product(a, b):
    x = a-a.mean(axis=0)
    y = b-b.mean(axis=0)
    z = x.T @ y/(np.linalg.norm(x.sum(axis=1))*np.linalg.norm(y.sum(axis=1)))
    close(z.sum(), linked(a.sum(axis=1), b.sum(axis=1)))
    return dict(both_7=float(z[0, 0]), early_7_only=float(z[0, 1]),
                late_7_only=float(z[1, 0]), neither_7=float(z[1, 1]))


def order(a, b):
    # Means of adjacent months share an interval. Group actual dated products
    # before centering and retain the entire centering correction separately.
    x, y = a.sum(axis=1), b.sum(axis=1)
    den = np.linalg.norm(x-x.mean())*np.linalg.norm(y-y.mean())
    raw = a.T @ b/den
    pieces = dict(earlier=float(np.triu(raw, 1).sum()), same=float(raw.trace()),
                  later=float(np.tril(raw, -1).sum()), centering=float(-len(x)*x.mean()*y.mean()/den))
    close(sum(pieces.values()), linked(x, y))
    return pieces


def stability(p, q, groups, holidays):
    first = direction(p, q)
    dates = np.array([[t['date'].toordinal() for t in w] for w in groups])
    for width in (1, 28):
        values = []
        for d in np.unique(dates):
            kept = ~((dates >= d) & (dates < d+width)).any(axis=1)
            values.append(direction(p[kept], q[kept])['gap'])
        first[f'omit_{width}d'] = [min(values), max(values)]
    clean = [not any(w[0]['date']-WEEK <= d <= w[-1]['date']+WEEK for d in holidays) for w in groups]
    first['holiday_free'] = direction(p[clean], q[clean])
    return first


def growth(values):
    require(np.all(values > 0), 'Log levels')
    return np.diff(np.log(values), axis=-1)


def pair(z):
    return np.column_stack((z[:-1], z[1:]))


def calendar(rows):
    labels = months(*PLAN['months'])
    common = [r for r in rows if r['day'] is not None and r['date'].strftime('%Y-%m') in labels]
    stamps = [r['date'] for r in common]
    match = np.equal.outer(labels, [d.strftime('%Y-%m') for d in stamps])
    totals = match.sum(axis=1)
    require(min(totals) >= 1, 'No calendar month may be silently omitted')
    end = np.zeros_like(match, dtype=float)
    end[np.arange(len(labels)), len(common)-1-match[:, ::-1].argmax(axis=1)] = 1
    avg = match/totals[:, None]
    regular = np.array([b-a == WEEK for a, b in zip(stamps, stamps[1:])])
    p, q = [np.array([r[k] for r in common]) for k in ('day', 'q')]
    result = {}
    groups = np.array([labels[i:i+3] for i in range(len(labels)-2)])
    options = [('mean', avg), ('end', end)]
    for px, pw in options:
        for qx, qw in options:
            result[px+'_'+qx] = omitted(pair(growth(pw @ p)), pair(growth(qw @ q)), groups)
    a, pa = split(p, avg, regular)
    b, qb = split(q, avg, regular)
    pieces = dict(same=product(a, b), price=product(a[:-1], b[1:]), volume=product(b[:-1], a[1:]))
    for k in ['price', 'volume']:
        close(sum(pieces[k].values()), result['mean_mean'][k])
    summary = dict(matched=len(stamps), regular=int(regular.sum()), unmatched_gap=int((~regular).sum()),
                   fewest=int(min(totals)), most=int(max(totals)), cases=result, components=pieces,
                   raw_timing=dict(price=order(pa[:-1], qb[1:]), volume=order(qb[:-1], pa[1:])))
    details = [dict(month=k, matched=int(totals[i]), price_regular=a[i-1, 0], price_other=a[i-1, 1],
                    quantity_regular=b[i-1, 0], quantity_other=b[i-1, 1])
               for i, k in enumerate(labels) if i]
    return summary, details


def arrays(win):
    return [np.array([[z[k] for z in w] for w in win]) for k in ('day', 'q')]


def profile(rows, windows, holidays):
    balanced = list(windows(rows, 'day', 5))
    d, v = [growth(z) for z in arrays(balanced)]
    out = []
    for lag in range(1, 5):
        regular = list(windows(rows, 'day', lag+1))
        a, b = [growth(z) for z in arrays(regular)]
        out.append(dict(lag=lag, all=stability(a[:, [0, -1]], b[:, [0, -1]], regular, holidays),
                        left=stability(d[:, [0, lag]], v[:, [0, lag]], balanced, holidays),
                        right=stability(d[:, [-1-lag, -1]], v[:, [-1-lag, -1]], balanced, holidays)))
    return out


def blocks(rows, quotes, windows):
    win = list(windows(rows, 'day', 11))
    groups, disjoint, prior, last = [], 0, None, None
    daily, unique = [], {}
    for w in win:
        first = w[0]['date']
        if prior is None or first-prior != WEEK:
            group = first
        if last is None or first > last:
            disjoint += 1
            last = w[-1]['date']
        prior = first
        groups.append([group])
        for i in range(10):
            unique[w[i]['date']] = (w[i:i+3], [group])
        ends = [w[t]['date'] for t in (3, 7, 11)]
        daily.append([np.mean([quotes[d] for d in (z-i*DAY for i in range(28)) if d in quotes])
                      for z in ends])
    p, q = [x.reshape(-1, 3, 4) for x in arrays(win)]
    result = {}
    for px, pp in [('end', p[:, :, -1]), ('mean', p.mean(axis=2)), ('daily', np.array(daily))]:
        for qx, qq in [('end', q[:, :, -1]), ('mean', q.mean(axis=2))]:
            if px == 'daily' and qx == 'end':
                continue
            result[px+'_'+qx] = omitted(growth(pp), growth(qq), groups)
    triads, ids = zip(*unique.values())
    p, q = arrays(triads)
    return dict(segments=len(set(r[0] for r in groups)), disjoint=disjoint,
                within_week=omitted(growth(p), growth(q), ids), cases=result)


def compute(rows, prices, windows, holidays):
    cal, detail = calendar(rows)
    return dict(calendar=cal, profile=profile(rows, windows, holidays),
                blocks=blocks(rows, prices, windows)), detail
