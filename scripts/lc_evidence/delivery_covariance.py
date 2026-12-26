"""#488. Dated actual and original-equilibrium covariance diagnostics."""

import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import delivery_market as market
from .live_factor_mix import FACTORS, ORDER
from .record import ROOT, finish, fingerprints, mapped, months, private_directory, read, require, rows


DOC = ROOT / 'references/lc_evidence_delivery_covariance_20261226.json'
SPEC = read(DOC)
BOOK, TAIL, REPORT = market.b, market.e, market.rep
KEYS = ('price', 'basis', 'relative_price', 'output', 'plan', 'execution',
        'stock', 'net_add', 'coverage')
PAIRS = (('price', 'output'), ('price', 'plan'), ('price', 'execution'),
         ('relative_price', 'execution'), ('repricing', 'output'), ('after_quote', 'output'),
         ('repricing', 'plan'), ('after_quote', 'plan'),
         ('repricing', 'execution'), ('after_quote', 'execution'),
         ('stock', 'output'), ('stock', 'plan'), ('stock', 'execution'),
         ('net_add', 'output'), ('net_add', 'execution'), ('stock', 'price'),
         ('stock', 'relative_price'), ('stock', 'after_quote'), ('coverage', 'output'))
SPLITS = (('price', 'basis', 'relative_price'), ('relative_price', 'repricing', 'after_quote'),
          ('output', 'plan', 'execution'))
MODES = ('raw', 'prior', 'kernel')


def check(actual, expected, detail):
    require(np.allclose(actual, expected, atol=1.e-10, rtol=0.), detail)


def days(month):
    return monthrange(*map(int, month.split('-')))[1]


def data_panel(study, version, opening, observed):
    scope = BOOK.level.PIN
    plans = mapped(rows(study / '实据校核_20261225' / ('排产' + version) / 'issues.csv',
                        read(scope['live_plan'])['local_sha256']['issues.csv']), 'target')
    stocks = mapped(rows(study / '真实校准_20261225' / ('市场' + version) / 'monthly.csv',
                         read(scope['emp_market'])['local_sha256']['monthly.csv']), 'month')
    tail_output, tail_stock, _ = TAIL.sources(study, version)
    history = {month: (float(row['reported']), row['release'][:10]) for month, row in plans.items()}
    for month, plan in plans.items():
        previous = months('2024-06', month)[-2]
        row = (float(plan['prior']), plan['forecast'][:10])
        require(history.setdefault(previous, row) == row, 'Consecutive survey vintages differ')

    result = {}
    for month, obs in observed.items():
        key = 'book' if month in BOOK.DATES else 'tail'
        target = opening[key][month]
        previous = market.PRIOR[month]
        scale_ends = months('2024-06', target['month'])
        scale = None
        if len(scale_ends) >= 4:
            start, end = scale_ends[-4], scale_ends[-1]
            left, right = history[start], history[end]
            require(max(left[1], right[1]) < target['deadline'][:10], 'Scale uses a future release')
            scale = np.log((right[0] / days(end)) / (left[0] / days(start))) / 3.
        if key == 'book':
            q, lag_q = history[month][0], history[previous][0]
            stock, lag_stock = (float(stocks[t]['mysteel']) for t in (month, previous))
            planned = float(plans[month]['planned'])
            price, basis, h = obs['spot'], obs['prev'], obs['signal']
            price_columns = dict(price=price, basis=basis, relative_price=price-basis,
                                 repricing=h, after_quote=price-basis-h)
        else:
            q, lag_q = (float(tail_output[t]['调研产量吨']) for t in (month, previous))
            stock, lag_stock = (float(tail_stock[t]['数量吨']) for t in (month, previous))
            planned = float(tail_output[previous]['下月计划吨'])
            check([q, lag_q], [history[t][0] for t in (month, previous)], 'Extension output vintage')
            price_columns = {}
        check([np.log(q/lag_q), np.log(planned/lag_q), np.log(stock/lag_stock)],
              [obs['steel'], obs['g'], obs['stock']], 'Survey identities')
        values = dict(**price_columns, output=obs['steel'], plan=obs['g'],
                      execution=np.log(q/planned), stock=obs['stock'],
                      net_add=(stock-lag_stock)/lag_q, coverage=np.log((stock/q)/(lag_stock/lag_q)))
        result[month] = dict(values=values, scale=scale,
                             calendar=np.log(days(month)/days(previous)))
    return result


def branch_values(table, obs, has_price):
    raw, surprise, plan, basis, _, _, _ = market.features(table)
    column = {key: raw[:, :, j] for key, j in [('price', 0), ('output', 1), ('stock', 2)]}
    shape = raw.shape[:2]
    def level(key):
        return np.asarray([float(r[key]) for r in table]).reshape(shape)
    column.update(basis=np.broadcast_to(basis[:, None], shape), relative_price=surprise[:, :, 0],
                  plan=np.broadcast_to(plan[:, None], shape), execution=surprise[:, :, 1],
                  net_add=(level('c_physical')-level('p_physical'))/level('p_q'),
                  coverage=raw[:, :, 2]-raw[:, :, 1])
    keep = KEYS if has_price else KEYS[3:]
    cells = np.stack([column[k] for k in keep], axis=2)
    require(np.isfinite(cells).all(), 'Finite original branches')
    parent = np.ones(shape[0]) / shape[0]
    weights = {'raw': np.broadcast_to(parent[:, None] / 8., shape).copy()}
    if has_price:
        a, b = market.dc.sc.m.P['sensitivity'][0]
        energy = ((plan-obs['g'])/a)**2 + ((basis-obs['prev'])/b)**2
        parent = np.exp(-.5 * (energy - energy.min()))
        parent /= parent.sum()
        for mode in MODES[1:]:
            w = parent[:, None] * market.dc.likelihood(surprise[:, :, 0], obs['signal'], obs['sigma'], mode)
            weights[mode] = w / w.sum()
    return cells, weights


def covariance(a):
    centered = a - a.mean(axis=0)
    return centered.T @ centered / len(a)


SIGNS = np.stack([np.prod(ORDER[::2, :3][:, k], axis=1) for k in FACTORS], axis=1)
check(SIGNS.T @ SIGNS, 8. * np.eye(7), 'Orthogonal physical shocks')


def decompose(items, mode):
    """Separate the date, parent-history and child-innovation covariances."""
    averages, parents, children, total_second = [], [], [], []
    factors = []
    for cells, laws in items:
        law = laws[mode]
        mass = law.sum(axis=1)
        require((mass > 0.).all(), 'Every parent retained')
        check(mass.sum(), 1., 'Unit monthly probability')
        conditional = law / mass[:, None]
        by_parent = np.einsum('ij,ijk->ik', conditional, cells)
        mean = mass @ by_parent
        averages.append(mean)
        dc = by_parent - mean
        dw = cells - by_parent[:, None, :]
        parents.append(np.einsum('i,ij,ik->jk', mass, dc, dc))
        children.append(np.einsum('ij,ijk,ijl->kl', law, dw, dw))
        total_second.append(np.einsum('ij,ijk,ijl->kl', law, cells, cells))
        if mode == 'raw':
            check(conditional, np.full_like(law, 1./8.), 'Original innovation probabilities')
            coefficients = np.einsum('ij,nik->njk', SIGNS, cells)/8.
            check(by_parent[:, None, :]+np.einsum('ij,njk->nik', SIGNS, coefficients), cells,
                  'Physical shock reconstruction')
            one = np.einsum('n,nij,nik->ijk', mass, coefficients, coefficients)
            check(one.sum(axis=0), children[-1], 'Physical shock additivity')
            factors.append(one)
    averages = np.asarray(averages)
    parts = dict(dates=covariance(averages), parents=np.mean(parents, axis=0),
                 innovations=np.mean(children, axis=0))
    total = sum(parts.values())
    level = averages.mean(axis=0)
    check(total, np.mean(total_second, axis=0)-np.outer(level, level), 'Total covariance identity')
    if factors:
        parts.update({f'factor_{"_".join(str(i+1) for i in k)}': v
                      for k, v in zip(FACTORS, np.mean(factors, axis=0), strict=True)})
    return averages, total, parts


def separate_scale(matrix, scale):
    mean = matrix.mean(axis=0)
    relative = scale-scale.mean()
    denominator = relative @ relative
    require(denominator > 1.e-14, 'Scale proxy has zero variance')
    fitted = relative[:, None] * ((relative @ (matrix-mean))/denominator)
    residual = matrix-fitted
    check(relative @ residual, np.zeros(matrix.shape[1]), 'Scale projection orthogonality')
    check(covariance(residual)+covariance(fitted), covariance(matrix), 'Scale covariance additivity')
    return residual


def linked_masks(dates, extra=None):
    """Remove both changes using a source level; also drop scale-dependent rows if asked."""
    links = [{d, market.PRIOR[d]} for d in dates]
    if extra:
        links = [a | b for a, b in zip(links, extra, strict=True)]
    return [np.asarray([month not in group for group in links]) for month in sorted(set.union(*links))]


def describe(matrix, keys, ref):
    def pairs(i, j):
        c = matrix[i, j]
        own = np.sqrt(max(0., matrix[i, i])*max(0., matrix[j, j]))
        scale = np.sqrt(max(0., ref[i, i])*max(0., ref[j, j]))
        return dict(cov=round(float(c), 10), corr=round(float(c/own), 8) if own > 1.e-14 else None,
                    scaled=round(float(c/scale), 8) if scale > 1.e-14 else None)
    for total, *parts in SPLITS:
        if all(k in keys for k in (total, *parts)):
            check(matrix[keys.index(total)], sum(matrix[keys.index(k)] for k in parts), 'Covariance split')
    return {a+'_'+b: pairs(keys.index(a), keys.index(b)) for a, b in PAIRS if a in keys and b in keys}


def contributions(matrix, rows, cols, keys, reference):
    return {a+'_'+b: round(float(matrix[keys.index(a), keys.index(b)]/reference), 8)
            for a in rows for b in cols} if reference > 1.e-14 else {}


def delete_ranges(series, keys, dates, scale=None, extra=None):
    values = {a+'_'+b: [] for a, b in PAIRS if a in keys and b in keys}
    for mask in linked_masks(dates, extra):
        if mask.sum() < 3:
            continue
        z = series[mask]
        if scale is not None:
            z = separate_scale(z, scale[mask])
        v = covariance(z)
        for k, d in describe(v, keys, v).items():
            if d['corr'] is not None:
                values[k].append(d['corr'])
    return {k: [min(v), max(v), len(v)] for k, v in values.items() if v}


def score(dates, data, model=None, opening=None):
    if len(dates) < 5:
        return dict(n=len(dates), status='insufficient_months')
    keys = tuple(data[dates[0]]['values'])
    obs = np.asarray([[data[d]['values'][k] for k in keys] for d in dates])
    actual = covariance(obs)
    # Pairwise identity is separate from the centered moment calculation.
    diffs = obs[:, None, :]-obs[None, :, :]
    check(actual, np.einsum('ijk,ijl->kl', diffs, diffs)/(2.*len(obs)**2), 'Independent survey moment')
    result = dict(n=len(dates), observed=describe(actual, keys, actual),
                  observed_linked=delete_ranges(obs, keys, dates))
    if 'price' in keys:
        norm = np.sqrt(actual[keys.index('price'), keys.index('price')]*
                       actual[keys.index('output'), keys.index('output')])
        result['market_cells'] = contributions(actual, ('basis', 'repricing', 'after_quote'),
                                                ('plan', 'execution'), keys, norm)
        if result['market_cells']:
            require(abs(sum(result['market_cells'].values())
                        -result['observed']['price_output']['corr']) <= 5.e-8, 'Market cell additivity')
    j = [keys.index(k) for k in ('output', 'plan')]
    calendar = np.array([data[d]['calendar'] for d in dates])
    daily = obs.copy()
    daily[:, j] -= calendar[:, None]
    daily[:, keys.index('coverage')] += calendar
    result['calendar_adjusted'] = describe(covariance(daily), keys, actual)
    result['calendar_linked'] = delete_ranges(daily, keys, dates)
    eligible = np.array([data[d]['scale'] is not None for d in dates])
    count = int(eligible.sum())
    result['scale'] = dict(n=count)
    if count >= 5:
        subset = [d for d in dates if data[d]['scale'] is not None]
        control = np.array([data[d]['scale'] for d in subset])
        endpoints = [months('2024-06', opening[d]['month'])[-4::3] for d in subset]
        extra = [set(end) for end in endpoints]
        original = covariance(obs[eligible])
        corrected = separate_scale(obs[eligible], control)
        result['scale'].update(before=describe(original, keys, original),
                               after=describe(covariance(corrected), keys, original),
                               linked=delete_ranges(obs[eligible], keys, subset, control, extra))
    if model is None:
        return result
    skeys = KEYS if 'price' in keys else KEYS[3:]
    index = [keys.index(k) for k in skeys]
    ref = actual[np.ix_(index, index)]
    result['model'] = {}
    for mode in model[dates[0]][1]:
        means, total, parts = decompose([model[d] for d in dates], mode)
        summary = dict(means=describe(parts['dates'], skeys, ref), mixture=describe(total, skeys, ref),
                       linked=delete_ranges(means, skeys, dates),
                       components={k:describe(v, skeys, ref) for k, v in parts.items()})
        if 'price' in skeys:
            u, v = (skeys.index(k) for k in ('price', 'output'))
            norm = np.sqrt(ref[u,u]*ref[v,v])
            summary['model_cells'] = {k: contributions(x, ('basis', 'relative_price'),
                                      ('plan', 'execution'), skeys, norm)
                                      for k, x in dict(total=total, **parts).items()}
        if count >= 5:
            corrected = separate_scale(means[eligible], control)
            subref = original[np.ix_(index, index)]
            summary['scale'] = dict(before=describe(covariance(means[eligible]), skeys, subref),
                                    after=describe(covariance(corrected), skeys, subref),
                                    linked=delete_ranges(means[eligible], skeys, subset, control, extra))
        result['model'][mode] = summary
    return result


def load_scope(study, base, version, section, depth, obs, vintages):
    suffix = '' if section == 'book' else '后段'
    archive = base / ('交付树' + suffix + 'A')
    ledger = base / ('交付复核' + suffix + version)
    groups = list(REPORT.designs([depth]))
    cases = {}
    receipt = {}
    for case in groups:
        pin, (_, calendar, branches) = REPORT.record(ledger, archive, *case)
        require(pin['scope'] == section, 'Opened the wrong ledger')
        receipt[pin['name']] = REPORT.replicas(base/('交付复核'+suffix+'A'),
                                     base/('交付复核'+suffix+'B'), case)['receipts']
        for shift in BOOK.P['offsets']:
            name = pin['name'] + '_' + str(shift)
            cases[name] = {}
            subset = [r for r in calendar if int(r['shift']) == shift]
            require({r['date'] for r in subset} == set(vintages), 'Dated openings retained')
            receipt[name] = {}
            for row in subset:
                date = row['date']
                target = vintages[date]
                require(row['balance'] == target['month'] and int(row['layer']) == target['layer'],
                        'Wrong date-specific inherited state')
                status = row['status']
                receipt[name][date] = status
                data = [r for r in branches if r['date'] == date and int(r['shift']) == shift]
                if status == 'accepted':
                    check(float(row['opening']), target['opening'], 'Opening coverage differs from survey')
                    require(len(data) == 8**(target['layer']+1), 'Physical branch count')
                    cases[name][date] = branch_values(data, obs[date], section == 'book')
                else:
                    require(not data and status in ('failed', 'blocked'), 'Unaccepted outcome')
    return cases, receipt


def build(study, base, version, dest, depth):
    opening = {k: s.vintages(study, version) for k, s in REPORT.SOURCES.items()}
    observed = market.panel(study, version)
    panel = data_panel(study, version, opening, observed)
    output, dates_table = {}, []
    for section, vintages in opening.items():
        cells, receipts = load_scope(study, base, version, section, depth, observed, vintages)
        common = set.intersection(*(set(v) for v in cells.values()))
        names = ['extension'] if section == 'tail' else SPEC['windows'][:-1]
        cases = {}
        for name, sample in cells.items():
            cases[name] = {}
            for window in names:
                dates = market.WINDOWS[window]
                avail = [d for d in dates if d in sample]
                paired = [d for d in dates if d in common]
                cases[name][window] = dict(available=score(avail, panel, sample, vintages),
                              common=score(paired, panel, sample, vintages) if paired!=avail else None)
            for date in vintages:
                values = panel[date]
                dates_table.append(dict(section=section, design=name, date=date,
                                        status=receipts[name][date], scale=values['scale'],
                                        **{k: values['values'].get(k) for k in (*KEYS,'repricing','after_quote')}))
        truth = {w:score(market.WINDOWS[w], panel, opening=vintages) for w in names}
        output[section] = dict(common=len(common), cases=cases, truth=truth, receipts=receipts)
    dest = private_directory(dest)
    return finish(dest, dict(id=SPEC['id'], depth=depth, minimum_months=5, **output,
                  sha256_lf=fingerprints([*market.FILES, DOC, Path(__file__).resolve()])), {'monthly.csv':dates_table})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ('study', 'base', 'dest'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--version', choices=('A','B'), required=True)
    cli.add_argument('--depth', choices=BOOK.P['depths'], default=4, type=int)
    try:
        result = build(**vars(cli.parse_args()))
    except AssertionError:
        raise SystemExit('Source verification failed; inspect the authorized inputs locally.') from None
    print('Depth', result['depth'], 'common main months', result['book']['common'],
          'common extension months', result['tail']['common'])
