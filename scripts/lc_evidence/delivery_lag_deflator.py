"""#590. Change only the measured spot outcome in the #586 sign comparison."""
import argparse
import json
from math import log
from pathlib import Path

import numpy as np

from . import delivery_lag_components as prior, emp_market as market
from .record import ROOT, check_hashes, digest, fingerprints, mapped, read, require, rows


REG = ROOT/'references/lc_evidence_delivery_lag_deflator_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_deflator_20261226.json'
diagnosis, cov = prior.base, prior.cov
FILES = list(dict.fromkeys([*prior.FILES, prior.PUBLIC, *market.FILES, market.OUT,
                            REG, Path(__file__).resolve()]))
DAYS = tuple(diagnosis.DAYS)
WINDOWS = {'all_targets': 22, 'before_quote': 6}
CUTS = {'target': 22, 'announcement': 21}
UNITS = ('real', 'nominal')
METRICS = ('observed_covariance', 'cross', 'gain', 'basis_plan')
EPS = prior.EPS


def quotes(table, dates):
    """Retrieve each true calendar predecessor before applying any sample mask."""
    source = mapped(table, 'month')
    result = []
    for d in dates:
        p = market.src.shift(d, -1)
        require(p in source and d in source, 'Missing adjacent quote')
        first, last = source[p], source[d]
        require(all(int(r['rank']) == 10 and r['day'][:7] == r['month'] for r in (first, last))
                and first['contract'] == 'LC'+d[2:].replace('-', ''), 'Tenth session and target expiry')
        s0, s1, c0, c1, f0 = (float(r[k]) for r, k in (
            (first, 'spot'), (last, 'spot'), (first, 'cpi'), (last, 'cpi'), (first, 'close')))
        require(np.isfinite([s0, s1, c0, c1, f0]).all() and min(s0, s1, c0, c1, f0) > 0.,
                'Positive price levels')
        real, prev = float(last['dp']), log(f0/s0)
        nominal = real + log(c1/c0)
        require(abs(nominal-float(last['dp_nominal'])) <= EPS and abs(nominal-log(s1/s0)) <= EPS
                and abs(prev-float(first['basis'])) <= EPS, 'Real, nominal and prior spread identities')
        result.append((real, nominal, prev))
    return np.asarray(result)


def inputs(paths, home):
    require(len(paths) == 2 and all(p.resolve().is_relative_to(home) and
            not p.resolve().is_relative_to(ROOT) for p in paths)
            and not paths[0].samefile(paths[1]), 'Two separate private copies')


def load_quotes(study):
    expected = market.validate(read(market.OUT))['local_sha256']['monthly.csv']
    paths = [study/'真实校准_20261225'/('市场'+v)/'monthly.csv' for v in 'AB']
    inputs(paths, study)
    tables = [rows(p, expected) for p in paths]
    require(tables[0] == tables[1] and [r['month'] for r in tables[0]] == market.src.DATES
            and all(digest(p) == expected for p in paths), 'Both complete #321 monthly ledgers')
    return quotes(tables[0], DAYS)


def compare(obs, model, prices):
    """Columns of prices are dp, dp plus log CPI growth, and prior log F/S."""
    n = len(obs)
    require(n >= 6 and obs.shape == model.shape == (n, 4) and prices.shape == (n, 3)
            and np.isfinite([obs, model]).all() and np.isfinite(prices).all(), 'Common finite panel')
    p, q = cov.totals(obs)
    require(np.max(abs(p-prices[:, 0])) <= EPS and np.max(abs(obs[:, 0]-prices[:, 2])) <= EPS,
            'Same original real spot and same previous quote as #586')
    def score(price):
        relative = prior.incremental(price-obs[:, 0], model[:, 1])
        hybrid = cov.covariance(obs[:, 0]+model[:, 1], obs[:, 2]+model[:, 3])
        return dict(observed_covariance=prior.direction(cov.covariance(price, q)),
                    cross=relative['cross'], gain=relative['gain'], basis_plan=prior.direction(hybrid))
    return dict(months=n, real=score(p), nominal=score(prices[:, 1]))


def aggregate(records):
    def counts(unit):
        return {k: {s: sum(r[unit][k] == s for r in records) for s in cov.SIGNS}
                for k in METRICS}
    changed = {k: sum(r['real'][k] != r['nominal'][k] for r in records) for k in METRICS}
    return dict(panels=len(records), real=counts('real'), nominal=counts('nominal'), changed=changed)


def evaluate(data, prices, masks):
    result = {}
    for arm in cov.MODELS:
        def at(keep):
            return compare(data['observed'][keep], data[arm][keep], prices[keep])
        result[arm] = dict(all_targets=at(np.ones(len(DAYS), dtype=bool)),
                           before_quote=at(masks['before_quote'][0]),
                           **{k: aggregate([at(keep) for keep in masks[k]]) for k in CUTS})
    return result


def check_window(row, n):
    require(set(row) == {'months', *UNITS} and type(row['months']) is int and row['months'] == n,
            'Fixed sample size')
    for unit in UNITS:
        z = row[unit]
        prior.directions(z, METRICS)
        require(z['cross'] != 'negative' or z['gain'] != 'positive', 'MSE projection identity')
    require(row['real']['basis_plan'] == row['nominal']['basis_plan'], 'No price outcome in hybrid')


def check_group(row, n):
    require(set(row) == {'panels', 'changed', *UNITS} and type(row['panels']) is int
            and row['panels'] == n and all(set(row[k]) == set(METRICS) for k in (*UNITS, 'changed')),
            'All metrics on all masks')
    for unit in UNITS:
        z = row[unit]
        for f in z.values():
            diagnosis.frequencies(f, cov.SIGNS, n)
        require(z['cross']['negative']+z['gain']['positive'] <= n, 'Group projection identity')
    for k, changed in row['changed'].items():
        a, b = row['real'][k], row['nominal'][k]
        min_same = max(0, max(a[s]+b[s]-n for s in cov.SIGNS))
        max_same = sum(min(a[s], b[s]) for s in cov.SIGNS)
        require(type(changed) is int and min_same <= n-changed <= max_same,
                'Change counts consistent with paired sign frequencies')
    require(row['changed']['basis_plan'] == 0, 'Invariant on every mask')


def portable(q):
    check_hashes(q, FILES)
    market.validate(read(market.OUT))
    original, earlier = read(prior.PUBLIC), read(diagnosis.PUBLIC)
    prior.portable(original)
    require(q['id'] == read(REG)['id'] == 590 and set(q) == {'id', 'sha256_lf', 'groups'}
            and set(q['groups']) == set(original['groups']), 'All signed #586 rules')
    diagnosis.lag.validate_counts(q['groups'])
    observed = {}
    for key, arms in q['groups'].items():
        require(set(arms) == set(cov.MODELS), 'Two models')
        for arm, tests in arms.items():
            require(set(tests) == {*WINDOWS, *CUTS}, 'Same #586 masks')
            for name, row in tests.items():
                ref = original['groups'][key][arm][name]
                if name in WINDOWS:
                    check_window(row, WINDOWS[name])
                    sign = ref['clock']['monthly']['observed_covariance']
                else:
                    check_group(row, CUTS[name])
                    cuts = earlier['groups'][key]['covariance']['mask_groups']
                    sign = cuts[name]['covariance']['observed']
                rel = ref['residuals']['relative']
                require(row['real'] == dict(observed_covariance=sign, cross=rel['cross'],
                                             gain=rel['gain'], basis_plan=ref['swaps']['basis_plan']),
                        'Original signs agree with #586 and #580')
                record = [row[unit]['observed_covariance'] for unit in UNITS]
                if name in CUTS:
                    record.append(row['changed']['observed_covariance'])
                require(observed.setdefault(name, record) == record, 'Identical observed series')


def release(base):
    root = Path(base).resolve()
    require(not root.is_relative_to(ROOT), 'Use the external authorized archive')
    proof = fingerprints(FILES)
    original = read(prior.PUBLIC)
    prior.portable(original)
    signed = read(diagnosis.lag.PUBLIC)
    prices = load_quotes(root.parent)
    a, b = [diagnosis.calendar.clock_read(root.parent, v)[0] for v in 'AB']
    require(a == b, 'Same signed announcement calendar')
    masks = diagnosis.masks(a, diagnosis.timing.private_flags(root.parent))
    groups = {}
    for key, ref in original['groups'].items():
        paths = [root/'载荷核查572'/key/v/'audit.json' for v in 'AB']
        inputs(paths, root)
        pins = [digest(p) for p in paths]
        first, second = map(read, paths)
        check_hashes(first, diagnosis.lag.FILES)
        require(first == second and first['scored']['policy'] == key
                and diagnosis.lag.projection(first) == signed['groups'][key], 'Same signed #572 pair')
        data = cov.panels(first['scored'])
        require(prior.evaluate(data, masks) == ref, 'Reproduce all #586 signs and frequencies first')
        groups[key] = evaluate(data, prices, masks)
        require(pins == [digest(p) for p in paths], 'Stable signed receipts')
    q = dict(id=590, sha256_lf=proof, groups=groups)
    portable(q)
    return q


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path)
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    require(args.base or args.check, 'Authorized archive or portable check required')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        require(q == read(PUBLIC), 'Stable comparison')
        print('Verified #590', 'authorized' if args.base else 'portable')
    else:
        print(json.dumps(q, indent=2, allow_nan=False))
