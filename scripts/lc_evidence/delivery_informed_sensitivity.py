"""#548. Count-only perturbations of paired historical plan-conditioned comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import delivery_history_clock as clock
from . import delivery_history_directions as directions
from . import delivery_informed_report as report
from . import delivery_informed_vintage as vintage
from .delivery_history_release import validate_counts
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT / 'references/lc_evidence_delivery_informed_sensitivity_20261226.json'
REG_SHA = '935fed9e3ef6619fabf1f77f0e16a601bc24bef60aedafb04a129044c958fde8'
FILES = list(dict.fromkeys([*report.FILES, *clock.FILES, Path(clock.deletion.__file__).resolve(),
                           REG, Path(__file__).resolve()]))
market = clock.market
DAYS = tuple(market.seq.DAYS)
FAMILIES = tuple(map(str, report.market.FAMILIES))
MATCH = {'spot': (0,), 'output': (1,), 'pq': (0, 1)}
GROUPS = ('target', 'opening', 'span', 'announcement', 'year', 'equal_halves')
MIN = directions.MIN_OBSERVATIONS
EPS = clock.EPS


def issue_identity(issue, forecast):
    source = issue['plan_source' if forecast else 'report_source']
    stamp = issue['forecast' if forecast else 'release']
    require(bool(source) and bool(stamp), 'Signed issue identity and date')
    vintage.day(stamp)
    return source, stamp


def issue_links(openings, issues):
    """Retain original release identities privately, from inputs and both scoring roles."""
    by_target = {}
    inherited = set()
    for opening, row in openings.items():
        first = row['first']
        require(first == market.month_offset(opening, 1), 'One registered first decision')
        origin = issue_identity(issues[first], True)
        require(origin[1] == row['release'] and origin not in inherited, 'Unique original first issue')
        inherited.add(origin)
        for target in row['dates']:
            scoring = issue_identity(issues[target], True)
            outcome = issue_identity(issues[target], False)
            require(scoring[1] == row['deadlines'][target] and
                    vintage.day(origin[1]) < vintage.day(scoring[1]) < vintage.day(outcome[1]) and
                    target not in by_target, 'First release precedes target scoring and realization')
            require(market.opening(target)[0] == opening, 'Original shared measured opening')
            by_target[target] = dict(opening=opening, first=origin, scores={scoring, outcome})
    require(tuple(by_target) == DAYS and len(inherited) == len(vintage.OPENINGS),
            'Complete original target and first-issue ledger')
    return by_target


def perturbations(dates, links):
    require(tuple(links) == DAYS and dates == [d for d in DAYS if d in set(dates)],
            'Masks use the signed calendar and exact common targets')
    opening, span = (clock.deletion.masks(dates, rule)[1] for rule in clock.RULES)
    for day in dates:
        require(links[day]['opening'] == market.opening(day)[0], 'Same certified opening as #541')
    first_issues = {row['first'] for row in links.values()}
    used = [{links[d]['first'], *links[d]['scores']} for d in dates]
    omitted_issues = sorted(first_issues.intersection(set().union(*used)))
    announcement = np.array([[issue not in exposed for exposed in used] for issue in omitted_issues],
                            dtype=bool)
    calendar_years = sorted({d[:4] for d in DAYS})
    annual = np.array([[d[:4] == year for d in dates] for year in calendar_years], dtype=bool)
    mid = len(DAYS) // 2
    equal = np.array([[d in block for d in dates] for block in (DAYS[:mid], DAYS[mid:])], dtype=bool)
    result = dict(target=~np.eye(len(dates), dtype=bool), opening=opening, span=span,
                  announcement=announcement, year=annual, equal_halves=equal)
    require(tuple(result) == GROUPS and all(z.ndim == 2 and z.shape[1] == len(dates)
                                           for z in result.values()), 'Registered partition shapes')
    return result


def models_and_dates(scored):
    models = scored['models']
    require((scored['id'], scored['family']) == (546, 544)
            and scored['fields'] == list(market.FIELDS) and set(models) == set(FAMILIES),
            'Exact three-family forecast axes')
    original = set(DAYS)
    cohorts = []
    for row in models.values():
        sample = set(row['series'])
        missing = set(row['coverage']['missing'])
        require(sample.isdisjoint(missing) and sample | missing == original and
                row['coverage']['expected'] == len(DAYS) and row['coverage']['n'] == len(sample),
                'Every registered target scored or signed missing')
        cohorts.append(sample)
    common = set.intersection(*cohorts)
    dates = [d for d in DAYS if d in common]
    require(all(r['monthly']['common']['dates'] == dates and
                r['monthly']['common']['n'] == len(dates) for r in models.values()),
            'Exactly the same signed common calendar')
    return models, dates


def covariance(panel):
    return directions.sign(float(market.signs.moments(panel)[0, 1]), EPS)


def matches(actual, predicted):
    observed = market.seq.signs(actual)
    predicted = market.seq.signs(predicted)
    return {k: int((observed[:, axes] == predicted[:, axes]).all(axis=1).sum())
            for k, axes in MATCH.items()}


def metrics(actual, direct, models):
    denominator = np.square(actual).sum(axis=0)
    valid = bool((denominator > EPS).all())
    reference = matches(actual, direct)
    direct_error = np.square(direct - actual).sum(axis=0)
    results = {}
    for name, fit in models.items():
        hits = matches(actual, fit)
        advantage = {k: directions.sign(hits[k] - reference[k]) for k in MATCH}
        delta = direct_error - np.square(fit - actual).sum(axis=0)
        joint = directions.sign(float(np.mean(delta / denominator)), EPS) if valid else None
        results[name] = dict(covariance=covariance(fit), matches=hits,
                             match_advantage=advantage, joint_error_gain=joint)
    return dict(actual_covariance=covariance(actual), direct_covariance=covariance(direct),
                direct_matches=reference, families=results)


def frequency(values, full):
    return {
        'positive': values.count('positive'),
        'negative': values.count('negative'),
        'zero': values.count('zero'),
        'uninformative': values.count(None),
        'same_as_full': sum(v == full for v in values if v is not None),
    }


def stability(actual, direct, fits, subsets, full):
    retained = [metrics(actual[keep], direct[keep], {f: a[keep] for f, a in fits.items()})
                for keep in subsets if int(keep.sum()) >= MIN]
    families = {}
    for f, baseline in full['families'].items():
        records = [z['families'][f] for z in retained]
        families[f] = {
            **{k: frequency([z[k] for z in records], baseline[k])
               for k in ('covariance', 'joint_error_gain')},
            'match_advantage': {k: frequency([z['match_advantage'][k] for z in records],
                                             baseline['match_advantage'][k]) for k in MATCH},
        }
    return {
        'panels': len(subsets),
        'suppressed_panels': len(subsets) - len(retained),
        **{k: frequency([z[k] for z in retained], full[k])
           for k in ('actual_covariance', 'direct_covariance')},
        'families': families,
    }


def check_full(full, models, scope):
    for f, row in models.items():
        signed = row['monthly']['common']
        registered = signed['market'][scope]
        actual = directions.sign(registered['covariance'], EPS)
        between = directions.sign(signed['covariance']['between'], EPS)
        match = full['families'][f]['matches']
        require(actual == full['actual_covariance'] and between == full['families'][f]['covariance']
                and all(match[k] == registered['forecast']['direction_hits'][k]
                        and full['direct_matches'][k] == registered['direct']['direction_hits'][k]
                        for k in MATCH), 'Original whole-window covariance and match counts')


def summary(scored, links):
    """Private #546 score data in, aggregate sensitivity counts out."""
    models, dates = models_and_dates(scored)
    n = len(dates)
    result = dict(expected=len(DAYS), common_months=n if n >= MIN else None,
                  restricted_common_window=int(n != len(DAYS)), scopes=None)
    if n < MIN:
        return result
    panel = scored['market']
    require(set(panel) == set(DAYS) and all(
        model['series'][d]['month'] == links[d]['opening'] for model in models.values() for d in dates),
        'Common observed market calendar and signed openings')
    fits = {f: np.asarray([z['series'][d]['mean'] for d in dates], dtype=float)
            for f, z in models.items()}
    direct = market.direct(panel, dates)
    require(all(z.shape == direct.shape == (n, len(market.FIELDS)) and np.isfinite(z).all()
                for z in (direct, *fits.values())), 'Finite original means and benchmark')
    masks = perturbations(dates, links)
    result['scopes'] = {}
    for scope in market.SCOPES:
        actual = market.observed(panel, dates, scope)
        require(np.isfinite(actual).all(), 'Finite original observations')
        full = metrics(actual, direct, fits)
        check_full(full, models, scope)
        result['scopes'][scope] = dict(full=full, sensitivity={
            label: stability(actual, direct, fits, keep, full) for label, keep in masks.items()
        })
    return result


def clock_read(study, edition):
    calendar = vintage.BOOK.vintages(study, edition)
    bundle, hashes = vintage.survey.read_survey(study, edition)
    openings = vintage.assemble(calendar, *bundle)
    return issue_links(openings, bundle[1]), hashes


def run(base, dest):
    require(digest(REG, True) == REG_SHA and len(DAYS) == 22 and MIN == 6, 'Registered sensitivity')
    base, dest = base.resolve(), dest.resolve()
    require(dest.parent == base and not base.is_relative_to(ROOT), 'Private study output')
    stamps = fingerprints(FILES)
    (a, ha), (b, hb) = (clock_read(base.parent, v) for v in 'AB')
    require(a == b, 'Both authorized survey-issue editions agree')
    root = base / '排产比较547'
    receipts, groups = {}, {}
    for ix, mode in report.src.h.r.keys():
        key = f'i{ix}_{mode}'
        paths = [root / key / edition / 'audit.json' for edition in 'AB']
        require(all(path.resolve().is_relative_to(base) for path in paths), 'Private paired #547 score copies')
        source_hashes = [digest(path) for path in paths]
        first, second = [read(path) for path in paths]
        for record in (first, second):
            check_hashes(record, report.FILES)
        require(first == second and first['scored']['policy'] == key
                and set(first) == {'scored', 'stats', 'index', 'sha256_lf'},
                'Exact independent #547 score copies and positioning rule')
        left = summary(first['scored'], a)
        right = summary(second['scored'], b)
        require(left == right and source_hashes == [digest(path) for path in paths], 'Stable replica replay')
        validate_counts(left)
        groups[key] = left
        receipts[key] = dict(zip(('A', 'B'), source_hashes, strict=True))
    require(stamps == fingerprints(FILES), 'Stable experiment fingerprints')
    result = dict(id=548, sha256_lf=stamps, survey_sha256={'A': ha, 'B': hb},
                  report_sha256=receipts, groups=groups)
    if dest.exists():
        require(read(dest) == result, 'Existing sensitivity certificate differs')
    else:
        with dest.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--dest', type=Path)
    args = parser.parse_args()
    output = run(args.base, args.dest or args.base / '排产敏感548.json')
    print(f"Verified #548 paired score sensitivities for {len(output['groups'])} rules")
