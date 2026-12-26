"""#535: market diagnostics from caller-certified, single-root #532 trees."""
from pathlib import Path

import numpy as np

from . import delivery_sequences as seq, delivery_signs as signs
from .delivery_previous_survey import month_offset
from .record import ROOT, fingerprints, read, require


REG = ROOT/'references/lc_evidence_delivery_history_market_20261226.json'
FILES = list(dict.fromkeys([*seq.FILES, *signs.FILES, REG, Path(__file__).resolve()]))
BASES = (489, 495)
FAMILIES = (*BASES, 532)
SCOPES = ('primary', 'steel')
FIELDS = ('spot', 'output', 'stock', 'premium')
LEDGER = ('spot', 'q', 'physical', 'forward')
TOL = 1.e-8


def signed(paths):
    """Reverify both editions of each fixed #510 and #514 comparator."""
    require(set(paths) == set(BASES), 'Separate #489 and #495 comparators')
    out = {}
    for family in BASES:
        sign_path, seq_path = map(Path, paths[family])
        require(all(not p.resolve().is_relative_to(ROOT) for p in (sign_path, seq_path)),
                'Private comparators')
        out[family] = (signs.validated(sign_path, family), seq.validate(seq_path, family))
    return out


def opening(d):
    layer = 2 + int(d == seq.news.DELAYED)
    return month_offset(d, -layer), layer


def calendar(info):
    """Register the opening-to-target map even for failed or unattempted trees."""
    dates = set(seq.DAYS)
    result = {}
    seen = set()
    for month, item in sorted(info.items()):
        targets = {}
        for d in item['dates']:
            if d in dates:
                expected, layer = opening(d)
                require(month == expected and d not in seen, 'Unique original measured end for each target')
                targets[d] = layer
                seen.add(d)
        if targets:
            result[month] = targets
    require(seen == dates, 'All 22 main targets assigned, including missing trees')
    return result


def observation_data(market_data):
    observations = {}
    for d in seq.DAYS:
        row = market_data[d]
        vals = {k: float(row[k]) for k in ('spot', *SCOPES, 'stock', 'basis', 'g', 'prev', 'signal')}
        require(np.isfinite(list(vals.values())).all(), 'Same complete market panel as #492')
        observations[d] = vals
    return observations


def observed(panel, dates, scope):
    return np.array([[panel[d][k] for k in ('spot', scope, 'stock', 'basis')] for d in dates])


def direct(panel, dates):
    return np.array([[panel[d]['prev']+panel[d]['signal'], panel[d]['g'], 0., 0.] for d in dates])


def levels(t, x, v, cover, denom, first, last):
    """Recover dated levels and verify transitions without allocating the terminal state."""
    require(len(x) == len(v) == 6 and all(a.shape == (8**j, 27) and b.shape == (8**j, 32)
                and np.isrealobj(a) and np.isrealobj(b) and np.isfinite(a).all() and np.isfinite(b).all()
                for j, (a, b) in enumerate(zip(x, v, strict=True))),
            'Full finite original d5 arrays')
    require((t.ns, t.nu) == (27, 32) and np.array_equal(t.prob, np.full(8, 1/8))
            and 0 < t.m.p.inventory_survival <= 1 and np.isfinite(cover) and cover > 0,
            'Original equal-weight economic tree and positive measurement')
    require(1 <= first < last < 5, 'Nonterminal parent and child decisions')
    root = t.allocation(x[0], v[0])
    q_root = float(root['q'][0])
    q_denom = q_root if denom == 'ratio' else float(t.m.c0.q)
    require(q_root > 0 and q_denom > 0 and np.isfinite(q_denom) and
            abs(float(root['physical'][0]) - cover*q_denom) <= TOL,
            'Measured end stock at depth zero uses the declared denominator')
    out = {}
    for j in range(first, last+1):
        z = t.allocation(x[j], v[j])
        y = np.column_stack([z[k] for k in LEDGER])
        require(y.shape == (8**j, 4) and np.isfinite(y).all() and np.all(y > 0.),
                'Positive dated spot, output, physical stock and futures prices')
        seq.cv.rr.close(y[:, 2], z['inv']+z['client']+z['earmarked'])
        if j > first:
            inherited = np.repeat(out[j-1][:, 2], 8)
            seq.cv.rr.close(y[:, 2], inherited*t.m.p.inventory_survival+y[:, 1]-z['physical_delivery'], TOL)
        if j < last:
            nxt = t.move(x[j], z).reshape(-1, t.ns)
            seq.cv.rr.close(nxt, x[j+1], 1.e-11)
        out[j] = y
    return out


def transitions(y, layer, h):
    result = []
    for j in range(layer, layer+h):
        u, w = y[j-1], y[j]
        delta = np.log(w[:, :3]/np.repeat(u[:, :3], 8, axis=0))
        result.append(np.column_stack((delta, np.log(w[:, 3]/w[:, 0]))))
    return result


def measure(values, month, layer):
    stock = seq.signs(values[:, 2])
    return dict(mean=values.mean(0).tolist(), cov=signs.moments(values).tolist(),
                directions=signs.direction(values).tolist(), month=month, child_layer=layer,
                remaining=5-layer, branches=len(values), stock_down=float((stock < 0).mean()))


def scan(t, loader, info, observations, denom, missing, blocks):
    series, failed = {}, {}
    paths = {str(h): {q: {} for q in SCOPES} for h in blocks}
    by_start = {d: [] for d in seq.DAYS}
    for h, selected in blocks.items():
        for w in selected:
            by_start[w[0]].append((h, w))
    for month, targets in calendar(info).items():
        tree = loader(month)
        if tree is None:
            reason = missing.get(month, 'no_certified_tree')
            require(isinstance(reason, str) and bool(reason), 'Explicit missing-archive reason')
            failed.update({d: dict(month=month, reason=reason) for d in targets})
            continue
        require(month not in missing, 'Accepted tree and failure cannot share an opening')
        first = min(targets.values())-1
        last = max(targets[d]+h-1 for d in targets for h, _ in by_start[d])
        y = levels(t, *tree, float(info[month]['amount']), denom, first, last)
        del tree
        for d, layer in targets.items():
            ns = by_start[d]
            changes = transitions(y, layer, max(h for h, _ in ns))
            require(len(changes[0]) == 8**layer, 'Matching #510 branch denominator')
            series[d] = measure(changes[0], month, layer)
            for h, w in ns:
                for q in SCOPES:
                    paths[str(h)][q][d] = seq.evaluate(changes[:h], observed(observations, w, q))
        del y
    return series, failed, paths


def legacy(family, key, receipt, blocks):
    sign, path = receipt
    require((sign['id'], path['id']) == (510, 514) and sign['family'] == path['family'] == family,
            'Signed comparators must match family and method')
    s, p = sign['cases'][key], path['cases'][key]
    recorded, failed = set(s['series']), set(s['missing'])
    require(recorded.isdisjoint(failed) and recorded | failed == set(seq.DAYS)
            and failed == set(p['failed']), 'Identical signed monthly and sequence support')
    result = {}
    for d, row in s['series'].items():
        mean, cov, direction = [np.asarray(row[k]) for k in ('mean', 'cov', 'directions')]
        require(mean.shape == (4,) and cov.shape == (4, 4) and direction.shape == (3,)
                and all(np.isfinite(z).all() for z in (mean, cov, direction)),
                'Signed first and second moment shapes')
        m, layer = opening(d)
        result[d] = dict(mean=row['mean'], cov=row['cov'], directions=row['directions'], month=m,
                         child_layer=layer-1, remaining=5-layer, branches=8**layer)
    paths = {}
    for h, selected in blocks.items():
        cal = p['calendar'][str(h)]
        require(cal['eligible'] == len(selected)
                and cal['missing'] == [w for w in selected if w[0] in failed],
                'Same original start dates and horizons')
        paths[str(h)] = {}
        for scope in SCOPES:
            rows = cal[scope]['individual']
            require(set(rows) == {w[0] for w in selected if w[0] in recorded}, 'Same signed path starts')
            for d, groups in rows.items():
                total = result[d]['branches']*8**(h-1)
                require(set(groups) == set(seq.GROUPS)
                        and all(g['total'] == total and 0 <= g['matches'] <= total for g in groups.values()),
                        'Matching same-lineage branch denominators')
            paths[str(h)][scope] = rows
    return result, s['missing'], paths


def directions(mean, actual):
    model, data = seq.signs(mean), seq.signs(actual)
    return {k: int(np.all(model[:, axes] == data[:, axes], axis=1).sum())
            for k, axes in seq.GROUPS.items()}


def loss(y, forecast):
    err = forecast-y
    den = np.square(y).sum(0)
    sse = np.square(err).sum(0)
    rel = [float(np.sqrt(a/b)) if b > seq.market.EPS else None for a, b in zip(sse, den, strict=True)]
    all_rel = None if None in rel else float(np.sqrt(np.mean(np.square(rel))))
    return dict(relative_rmse=rel, joint_relative_rmse=all_rel,
                mean_absolute_error=np.abs(err).mean(0).tolist(),
                direction_hits=directions(forecast, y))


def monthly(series, dates, panel):
    result = dict(n=len(dates), dates=dates)
    if not dates:
        return result
    rows = [series[d] for d in dates]
    m = np.array([z['mean'] for z in rows])
    s = seq.signs(m)
    up_down = int(((s[:, 0] > 0)&(s[:, 2] < 0)).sum())
    covariance = np.mean([row['cov'][0][1] for row in rows])
    between = signs.moments(m)[0, 1]
    result.update(mean=m.mean(0).tolist(), price_up=int((s[:, 0] > 0).sum()),
                  stock_down=int((s[:, 2] < 0).sum()), price_up_stock_down=up_down,
                  price_output_quadrants={f'{i},{j}': int(((s[:, 0] == i)&(s[:, 1] == j)).sum())
                                          for i in (-1, 0, 1) for j in (-1, 0, 1)},
                  branch_price_output_directions=np.mean([row['directions'] for row in rows], 0).tolist(),
                  covariance=dict(within=float(covariance), between=float(between),
                                  total=float(covariance+between)),
                  market={})
    if all('stock_down' in row for row in rows):
        result['branch_stock_down'] = float(np.mean([row['stock_down'] for row in rows]))
    baseline = direct(panel, dates)
    for q in SCOPES:
        y = observed(panel, dates, q)
        result['market'][q] = dict(covariance=float(signs.moments(y)[0, 1]),
                                   directions=signs.direction(y).tolist(),
                                   forecast=loss(y, m), direct=loss(y, baseline),
                                   direct_to_model=seq.news.contrast(y, baseline, m, dates))
    return result


def chain_summary(paths, starts):
    data = [{k: dict(z, reset=None) for k, z in paths[d].items()} for d in starts]
    return {k: {field: v[field] for field in ('n', 'any_path', 'distinct_choices', 'lost_chaining', 'mean_mass')}
            for k, v in seq.tally(data).items()}


def summarize(raw, blocks, panel):
    monthly_common = [d for d in seq.DAYS if all(d in raw[f][0] for f in FAMILIES)]
    table = {}
    for f, (series, missing, paths) in raw.items():
        available = [d for d in seq.DAYS if d in series]
        histories = {}
        for h, selected in blocks.items():
            key = str(h)
            starts = [w[0] for w in selected]
            own = [d for d in starts if d in series]
            common = [d for d in starts if d in monthly_common]
            histories[key] = dict(eligible=len(starts), missing=[w for w in selected if w[0] not in series],
                                  available=own, common=common,
                                  scopes={q: dict(available=chain_summary(paths[key][q], own),
                                                  common=chain_summary(paths[key][q], common)) for q in SCOPES})
        table[str(f)] = dict(coverage=dict(expected=len(seq.DAYS), n=len(available),
                                           status='full' if not missing else 'partial' if available else 'none',
                                           missing=missing), series=series, paths=paths,
                             monthly=dict(available=monthly(series, available, panel),
                                          common=monthly(series, monthly_common, panel)),
                             chains=histories)
    paired = {}
    for f in BASES:
        paired[str(f)] = {}
        within_pair = [d for d in seq.DAYS if d in raw[f][0] and d in raw[532][0]]
        for name, dates in (('within_pair', within_pair), ('common', monthly_common)):
            out = dict(n=len(dates), dates=dates, scopes={})
            if dates:
                original, new = [np.array([raw[k][0][d]['mean'] for d in dates]) for k in (f, 532)]
                out['scopes'] = {q: seq.news.contrast(observed(panel, dates, q), original, new, dates)
                                 for q in SCOPES}
            paired[str(f)][name] = out
    return table, paired


def build(t, load, info, market_data, *, ix, mode, denom, benchmarks, missing=None):
    """One rule, one denominator, one edition. The caller authenticates each #532 tree."""
    require(read(REG)['id'] == 535 and (ix, mode) in set(seq.r.keys())
            and denom in ('ratio', 'level') and set(benchmarks) == set(BASES),
            'Registered #535 case')
    require((t.ix, t.mode) == (ix, mode), 'One model policy only')
    if not callable(load):
        load = load.get
    missing = {} if missing is None else missing
    require(set(missing) <= set(info), 'Failure reasons keyed by measured month')
    panel = observation_data(market_data)
    blocks = seq.cohorts()
    before = fingerprints(FILES)
    key = f'i{ix}_{mode}'
    raw = {f: legacy(f, key, benchmarks[f], blocks) for f in BASES}
    raw[532] = scan(t, load, info, panel, denom, missing, blocks)
    models, contrasts = summarize(raw, blocks, panel)
    require(fingerprints(FILES) == before, 'Market diagnostic sources changed')
    return dict(id=535, policy=key, denominator=denom, values=list(FIELDS), sha256_lf=before,
                comparators={str(f): {str(z['id']):z['sha256_lf'] for z in benchmarks[f]} for f in BASES},
                market=panel, models=models, contrasts_to_532=contrasts)


def compare(a, b):
    """Private output. Only report edition agreement after complete equality."""
    require(a['id'] == b['id'] == 535 and a == b, 'A and B differ in the dated market diagnostic')
    return a
