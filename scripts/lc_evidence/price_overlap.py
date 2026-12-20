"""54e calendar. Split the realized price cross-product by quote date before aggregation.

No shuffling of returns, change in shocks or structural claims. The diagonal of
the centered product includes the finite-window mean correction, even at close.
"""
import argparse
from pathlib import Path

import numpy as np

from . import line_aligned as aligned
from .record import (VERIFY, check_hashes, close, fingerprints, finish, mapped, measurement,
                     months, private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_price_overlap_20261220.json'
FILES = [*aligned.FILES, aligned.OUT, Path(__file__).resolve()]
PLAN = dict(levels=['2022-12', '2025-04'], changes=['2023-02', '2025-04'],
            prices={'average': 0, 'last': 1}, groups=['current', 'carry', 'jensen', 'cpi'],
            volume='Sum printed sc, mica and salt before log differencing, no recycling.',
            key='Each return belongs to the month of its ending quote. First quote uses last '
                'valid quote of the previous month. Delete a paired row only after differencing.',
            decomposition='Within each window center each date column first. Sum price products '
                          'by identical date, different dates within month, distinct months, '
                          'Jensen and CPI. CPI includes its interactions with Jensen.',
            note='Ex post bookkeeping. Separate lag and current price means. No causal attribution.')
DAILY = ('same_date', 'within_month', 'across_months')
PARTS = (*DAILY, 'jensen', 'cpi')


def decompose(quotes, previous, cpi, rule):
    """One column per valid quote return. Rows are adjacent monthly changes."""
    cpi = np.asarray(cpi, float)
    m = len(quotes)
    require(rule in (0, 1) and m >= 4 and cpi.shape == (m,) and np.isfinite(cpi).all()
            and cpi.min() > 0 and np.isfinite(previous) and previous > 0, 'Calendar or base')
    count = np.array(list(map(len, quotes)))
    require(count.min() > 0, 'Empty month')
    prices = np.concatenate(quotes).astype(float)
    require(prices.ndim == 1 and np.isfinite(prices).all() and prices.min() > 0, 'Quotes')
    # w=1 for the close because every within-month return enters that level.
    daily = np.diff(np.log(np.r_[previous, prices]))
    current = np.zeros((m-1, len(prices)))
    carry = np.zeros_like(current)
    levels, jensen = [], []
    for j, size in enumerate(count):
        i = count[:j].sum()
        cols = slice(i, i+size)
        w = np.arange(size, 0, -1)/size if rule == 0 else np.ones(size)
        if j:
            current[j-1, cols] = daily[cols]*w
        if j < m-1:
            carry[j, cols] = daily[cols]*(1-w)
        z = prices[cols]
        level = z.mean() if rule == 0 else z[-1]
        levels.append(level)
        jensen.append(np.log(level)-np.log(z).mean() if rule == 0 else 0.)
    price = np.diff(np.log(np.asarray(levels)/cpi))
    components = np.column_stack((current.sum(1), carry.sum(1), np.diff(jensen), -np.diff(np.log(cpi))))
    error = abs(price-components.sum(1))
    require(error.max() < 1e-12, 'Monthly identity')
    return dict(dates=current+carry, month=np.repeat(np.arange(m), count),
                pieces=components, price=price, error=error)


def date_groups(x, y, calendar):
    """Raw sums for identical dates, other within-month pairs and all cross-month pairs."""
    same = float(np.sum(x*y))
    blocks = np.eye(int(calendar.max())+1)[calendar]
    monthly = float(np.sum((x @ blocks)*(y @ blocks)))
    all_pairs = float(x.sum(1) @ y.sum(1))
    return np.array([same, monthly-same, all_pairs-monthly])


def account(series, quantity, keep=None):
    q = np.asarray(quantity, float)
    require(q.shape == (len(series['price'])-1,) and np.isfinite(q).all(), 'Quantity dates')
    if keep is None:
        keep = np.ones(len(q), bool)
    q = q[keep]
    n = len(q)
    require(n >= 2, 'Short window')
    H = np.eye(n)-np.ones((n, n))/n
    require(np.ptp(q) > 0 and np.ptp(series['price'][1:][keep]) > 0
            and np.ptp(series['price'][:-1][keep]) > 0, 'Constant changes')
    q = H @ q
    p, lag = (H @ z[keep] for z in (series['price'][1:], series['price'][:-1]))
    sq, sp, sl = (float(np.linalg.norm(z)) for z in (q, p, lag))
    require(min(sq, sp, sl) > 0, 'Undefined normalization')
    x, y = series['dates'][1:][keep], series['dates'][:-1][keep]
    raw = date_groups(x, y, series['month'])/sq**2
    net = date_groups(H @ x, H @ y, series['month'])/sq**2
    correction = date_groups(x.sum(0, keepdims=True), y.sum(0, keepdims=True), series['month'])/(n*sq**2)
    require(abs(raw-correction-net).max() < 1e-11, 'Centering correction')
    a, b = (H @ z[keep] for z in (series['pieces'][1:], series['pieces'][:-1]))
    cross = a.T @ b/sq**2
    close(float(cross[:2, :2].sum()), float(net.sum()), 1e-11)
    # Add Jensen to the geometric component first, then apply the CPI correction.
    parts = dict(zip(DAILY, net.tolist(), strict=True))
    parts['jensen'] = float(cross[2, :3].sum()+cross[:2, 2].sum())
    parts['cpi'] = float(cross[3, :].sum()+cross[:3, 3].sum())
    total = float(p @ lag/sq**2)
    close(sum(parts.values()), total, 1e-11)

    def association(value, scale, terms):
        scores = terms.T @ q/(scale*sq)
        corr = float(value @ q/(scale*sq))
        close(float(scores.sum()), corr, 1e-11)
        return dict(corr=corr, terms=dict(zip(PLAN['groups'], scores.tolist(), strict=True)))

    return dict(n=n, sd_q=float(sq/np.sqrt(n-1)), price_ratio=sp/sq, lag_ratio=sl/sq,
                cov=total, autocorr=float(p @ lag/(sp*sl)), parts=parts,
                before_center=dict(zip(DAILY, raw.tolist(), strict=True)),
                subtract=dict(zip(DAILY, correction.tolist(), strict=True)),
                cross=cross.tolist(), now=association(p, sp, a), lag=association(lag, sl, b))


def level_check(quotes, previous, cpi, rule, q, result):
    """Independently build cumulative log-level exposures and every ordered date pair."""
    quotes = [np.asarray(a, float) for a in quotes]
    flat = np.concatenate(quotes)
    changes = np.diff(np.log(np.r_[previous, flat]))
    labels = np.repeat(np.arange(len(quotes)), list(map(len, quotes)))
    # Each quote inherits all previous returns. Average the level loadings (or
    # take the final row) and difference across months. No triangular weights.
    cumulative = np.tri(len(flat))
    exposure = np.stack([cumulative[labels == j].mean(0) if not rule else cumulative[labels == j][-1]
                         for j in range(len(quotes))])
    increments = np.diff(exposure, axis=0)*changes
    p, l = increments[1:], increments[:-1]
    full = (p-p.mean(0)).T @ (l-l.mean(0))/np.sum((q-q.mean())**2)
    date = np.eye(len(flat), dtype=bool)
    month = labels[:, None] == labels[None, :]
    nominal = np.log([a.mean() if not rule else a[-1] for a in quotes])

    def score(d):
        return np.cov(d[1:], d[:-1])[0, 1]/np.var(q, ddof=1)

    a = score(np.diff(nominal))
    checks = [full[date].sum(), full[month & ~date].sum(), full[~month].sum(),
              a-score(increments.sum(1)), score(np.diff(nominal-np.log(cpi)))-a]
    gap = max(abs(value-result['parts'][k]) for value, k in zip(checks, PARTS, strict=True))
    require(gap < 1e-12, 'Independent pair accounting')
    return float(gap)


def observations(base, e):
    src = aligned.inputs(base, e/'产能口径/正式核验')
    original = aligned.price_clocks(base, src)
    _, detail = aligned.ledger(src, *aligned.PLAN['main'])
    dates = months(*PLAN['levels'])
    require([r['month'] for r in detail] == dates[1:] and dates[2:] == months(*PLAN['changes']),
            '54e calendar')
    # Use printed quantities, not the feasible rounding witness constructed in 54e.
    q = np.diff(np.log([r['center'] for r in detail]))
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    data = measurement(home, 'daily_local.csv', '计算结果')
    book = mapped(measurement(home, 'months_local.csv', '计算结果'), 'month')
    previous = aligned.pc.windows(data, '2022-11', 1)[0][1]
    quotes, cpi = [], []
    for month in dates:
        group = aligned.pc.windows(data, month, 0)
        prices = np.asarray([p for _, p in group])
        require(len(group) == int(book[month]['P_n']), 'Quote count')
        close(float(prices.mean()), float(book[month]['P']), 1e-5)
        close(float(prices[-1]), float(book[month]['P_last']), 1e-5)
        quotes.append(prices)
        cpi.append(float(book[month]['cpi']))
    return quotes, previous, cpi, q, original


def sensitivity(series, q, name):
    rows = []
    for i, mask in enumerate(~np.eye(len(q), dtype=bool)):
        v = account(series, q, mask)
        rows.append(dict(clock=name, omitted=i, cov=v['cov'], **v['parts'],
                         excluding_diagonal=v['cov']-v['parts']['same_date'],
                         now=v['now']['corr'], lag=v['lag']['corr']))
    summary = {}
    for key in ('cov', *PARTS, 'excluding_diagonal', 'now', 'lag'):
        x = [r[key] for r in rows]
        summary[key] = dict(low=min(x), high=max(x), positive=sum(a > 0 for a in x))
    return rows, summary


def reference():
    src = aligned.validate(read(aligned.OUT))
    main, = (s['target'] for s in src['scenarios'] if [s['px'], s['pt']] == aligned.PLAN['main'])
    rows = {r['rule']: r for r in src['restriction']['full']}
    return main, rows


def validate(v):
    check_hashes(v, FILES)
    main, refs = reference()
    require(v['plan'] == PLAN and v['months'] == 29 and v['quotes'] == 584
            and list(v['clocks']) == list(PLAN['prices']), 'Scope')
    for name, rule in PLAN['prices'].items():
        r = v['clocks'][name]
        require(r['n'] == 27 and max(r['max_error'], r['pair_error']) < 1e-12 and list(r['parts']) == list(PARTS)
                and main['Q_sd'][0] <= r['sd_q'] <= main['Q_sd'][1], 'Monthly coverage')
        close(r['autocorr'], refs[rule]['autocorr'], 1e-11)
        close(r['cov'], r['autocorr']*r['price_ratio']*r['lag_ratio'], 1e-11)
        close(r['cov'], sum(r['parts'].values()), 1e-11)
        lo, hi = main['Q_sd']
        num = r['cov']*r['sd_q']**2
        for x, y in zip(aligned.divided(num, num, lo**2, hi**2), refs[rule]['cov'], strict=True):
            close(x, y, 1e-11)
        for k in DAILY:
            close(r['parts'][k], r['before_center'][k]-r['subtract'][k], 1e-11)
        matrix = np.asarray(r['cross'])
        require(matrix.shape == (4, 4) and np.isfinite(matrix).all(), 'Term matrix')
        close(matrix[:2, :2].sum(), sum(r['parts'][k] for k in DAILY), 1e-11)
        close(matrix[:3, :3].sum(), r['cov']-r['parts']['cpi'], 1e-11)
        close(matrix.sum(), r['cov'], 1e-11)
        for clock in ('now', 'lag'):
            a = r[clock]
            close(a['corr'], sum(a['terms'].values()), 1e-11)
            if rule == 0:
                low, high = main[clock+'_Q']
                require(low <= a['corr'] <= high, '54e volume comparison')
        if rule == 1:
            require(r['before_center']['same_date'] == r['before_center']['within_month'] == 0
                    and r['parts']['jensen'] == r['now']['terms']['carry'] ==
                    r['lag']['terms']['carry'] == 0, 'Last quote has no raw overlap')
        for t in r['delete_one'].values():
            require(t['low'] <= t['high'] and 0 <= t['positive'] <= 27, 'Deletion count')
    return v


def run(base, e, out):
    sig = fingerprints(FILES)
    quotes, previous, cpi, q, original = observations(base, e)
    clocks, checks, omissions = {}, [], []
    for name, rule in PLAN['prices'].items():
        series = decompose(quotes, previous, cpi, rule)
        values = account(series, q)
        err = series['error']
        p, l = original[rule]
        require(np.array_equal(l[1:], p[:-1]), 'Overlapping price dates')
        gap = abs(series['price']-np.r_[l[0], p])
        require(gap.max() < 1e-12, '54e price observations')
        checks.extend(dict(clock=name, index=i, reconstruction=float(x), original=float(y))
                      for i, (x, y) in enumerate(zip(err, gap, strict=True)))
        rows, sensitivity_stats = sensitivity(series, q, name)
        omissions.extend(rows)
        check = level_check(quotes, previous, cpi, rule, q, values)
        clocks[name] = dict(**values, pair_error=check, max_error=float(max(err.max(), gap.max())),
                            delete_one=sensitivity_stats)
    result = validate(dict(plan=PLAN, sha256_lf=sig, clocks=clocks,
                           months=len(quotes), quotes=sum(map(len, quotes))))
    private_directory(out)
    return finish(out, result, {'identity.csv': checks, 'delete_one.csv': omissions})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'e', 'out'):
        cli.add_argument('--'+k, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, validate(result))
    for label, rec in result['clocks'].items():
        print(label, rec['n'], rec['cov'], rec['parts'], rec['max_error'])
