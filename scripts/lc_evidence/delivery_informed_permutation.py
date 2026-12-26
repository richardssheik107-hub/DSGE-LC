"""#549. Can arbitrary paired permutations reverse the sign in the #547 means?"""
import argparse
from fractions import Fraction as F
import json
from math import isfinite, isqrt
from pathlib import Path

from . import delivery_informed_report as report
from .record import (ROOT, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)

REG = ROOT/'references/lc_evidence_delivery_informed_permutation_20261226.json'
P = read(REG)
FILES = list(dict.fromkeys([*report.FILES, REG, Path(__file__).resolve()]))
EPS = F(P['covariance_tolerance'])
DAYS = report.market.seq.DAYS
RULES = tuple(f'i{i}_{m}' for i, m in report.src.h.r.keys())
RELEASE = '审定汇总547.json'
SOURCE = '排产比较547'


def sign(value):
    return 'negative' if value < -EPS else 'positive' if value > EPS else 'zero'


def exact(x):
    require(type(x) in (float, int) and isfinite(x), 'Finite archived number')
    return F(x)


def covariance(x, y):
    """Population covariance of two aligned rational columns."""
    n = len(x)
    require(n == len(y) and n > 1, 'Aligned date columns')
    return (sum(a*b for a, b in zip(x, y, strict=True))*n-sum(x)*sum(y))*F(1, n*n)


def sqrt_upper(q):
    """Smallest dyadic upper bound on sqrt(q) on the fixed grid."""
    require(q >= 0, 'Nonnegative variance product')
    scale = 1 << P['root_bits']
    scaled = q*scale**2
    lower = isqrt(scaled.numerator//scaled.denominator)
    return F(lower + int(lower**2 < scaled), scale)


def bounds(base, changed):
    """The same permutation moves both increments. No reassignment of individual signs."""
    require(len(base) == len(changed) > 1 and all(len(r) == 2 for rows in (base, changed) for r in rows),
            'One price and output pair per family per date')
    def columns(rows):
        return tuple(tuple(map(exact, col)) for col in zip(*rows, strict=True))
    p, q = columns(base)
    u, v = columns(changed)
    dp = tuple(a-b for a, b in zip(u, p, strict=True))
    dq = tuple(a-b for a, b in zip(v, q, strict=True))
    fixed, paired = covariance(p, q), covariance(dp, dq)
    observed = covariance(u, v)
    cross = [(p, dq), (q, dp)]
    actual = [covariance(x, y) for x, y in cross]
    ordered = [covariance(sorted(x), sorted(y)) for x, y in cross]
    cauchy = [sqrt_upper(covariance(x, x)*covariance(y, y)) for x, y in cross]
    constant = fixed+paired
    require(observed == constant+sum(actual) and
            all(a <= b <= c for a, b, c in zip(actual, ordered, cauchy, strict=True)),
            'Exact covariance identity and conservative envelopes')
    return dict(base=fixed, increment=paired, observed=observed,
                cross_price_output=actual[0], cross_output_price=actual[1],
                sorted_upper=constant+sum(ordered), cauchy_upper=constant+sum(cauchy))


def measures(model, dates):
    rows = model['series']
    require(not model['coverage']['missing'] and set(rows) == set(DAYS) and
            model['monthly']['common']['dates'] == DAYS, 'Complete #547 schedule')
    means, within = [], F(0)
    for d in dates:
        row = rows[d]
        month, layer = report.market.market.opening(d)
        require(row['month'] == month and row['child_layer'] == layer-1 and
                row['branches'] == 8**layer and row['remaining'] == 5-layer,
                'Same opening and branch denominator')
        means.append(row['mean'][:2])
        within += exact(row['cov'][0][1])/len(dates)
    if dates == DAYS:
        p, q = zip(*means, strict=True)
        between = covariance(tuple(map(exact, p)), tuple(map(exact, q)))
        expected = dict(within=within, between=between, total=within+between)
        reported = model['monthly']['common']['covariance']
        require(all(abs(z-exact(reported[k])) <= EPS and sign(z) == sign(exact(reported[k]))
                    for k, z in expected.items()), 'Reproduced signed covariance decomposition')
    return means, within


def assess(models, dates):
    b, _ = measures(models['489'], dates)
    a, within = measures(models['544'], dates)
    result = bounds(b, a)
    result.update(within=within, total=within+result['observed'])
    return dict(n=len(dates), signs={k: sign(v) for k, v in result.items()},
                exact={k: str(v) for k, v in result.items()})


def public(result):
    """Only full-window signs and certificate counts may leave the private report."""
    require(result['id'] == 549 and set(result['cases']) == set(RULES), 'Four paired policies')
    groups = {}
    for k in RULES:
        full = result['cases'][k]['full']
        require(full['n'] == P['targets'] == len(DAYS), 'Full registered dates only')
        groups[k] = {key: sign(F(full['exact'][key])) for key in
                     ('base', 'increment', 'observed', 'within', 'total', 'cauchy_upper', 'sorted_upper')}
    out = dict(id=549, targets=P['targets'], groups=groups,
               certified_negative=sum(z['sorted_upper'] == 'negative' for z in groups.values()),
               cauchy_negative=sum(z['cauchy_upper'] == 'negative' for z in groups.values()))
    report.validate_counts(out)
    return out


def load(base, key, released):
    receipts = [base/SOURCE/key/ver/'audit.json' for ver in 'AB']
    require(all(p.resolve().is_relative_to(base) for p in receipts), 'Original private #547 reports')
    hashes = [digest(p) for p in receipts]
    left, right = map(read, receipts)
    require(left == right and left['stats'] == released['audit'] and left['stats']['accepted'] == 168,
            'Matching #547 editions and all signed pairs')
    check_hashes(left, report.FILES)
    scored = left['scored']
    check_hashes(scored, report.market.FILES)
    require(scored['policy'] == key and scored['fields'] == list(report.market.market.FIELDS)
            and len(scored['openings']) == P['openings']
            and all(r['accepted_pairs'] == 8 and not r['missing_pairs'] for r in scored['openings'].values())
            and report.market.summary(scored) == released['market'], 'Same #547 policy and release')
    require(hashes == [digest(p) for p in receipts], 'Stable private inputs')
    return scored['models'], hashes


def run(base, dest, check=False):
    base, dest = base.resolve(), dest.resolve()
    source = base/RELEASE
    require(not base.is_relative_to(ROOT) and dest != base and dest.is_relative_to(base)
            and source.resolve().is_relative_to(base) and not dest.is_relative_to((base/SOURCE).resolve()),
            'Separate private destination within the study')
    require(P['id'] == 549 and P['covariance_tolerance'] == report.market.seq.market.EPS
            and len(RULES) == 4 and len(DAYS) == 22, 'Unchanged design and covariance scale')
    stamp = fingerprints(FILES)
    prior = digest(source)
    release = json.loads(source.read_text(encoding='utf-8-sig'))
    report.portable(release)
    ordinary = [d for d in DAYS if d != report.market.seq.news.DELAYED]
    require(len(ordinary) == 21, 'One registered delayed transition')
    cases = {}
    for key in RULES:
        models, hashes = load(base, key, release['groups'][key])
        cases[key] = dict(receipts=hashes, full=assess(models, DAYS), ordinary=assess(models, ordinary))
    require(prior == digest(source) and stamp == fingerprints(FILES), 'Unchanged #547 and #549 inputs')
    result = dict(id=P['id'], sha256_lf=stamp, release=prior, cases=cases)
    summary = public(result)
    if check:
        require(read(dest/'audit.json') == result, 'Reproduce every private bound')
    else:
        write_json(private_directory(dest)/'audit.json', result)
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--dest', type=Path, required=True)
    cli.add_argument('--check', action='store_true')
    print(json.dumps(run(**vars(cli.parse_args())), indent=2, allow_nan=False))
