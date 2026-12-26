"""#565. Compare the signed local proposal with its actual nonlinear re-solve."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import delivery_memory_report as report, delivery_memory_support as support
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT / 'references/lc_evidence_delivery_news_distance_20261226.json'
FILES = list(dict.fromkeys([*report.FILES, *support.FILES, REG, Path(__file__).resolve()]))
DAYS = tuple(report.src.DAYS)
STATE = report.score.tangent.STATE
TOL = support.box.TOLERANCE


def _finite(value, shape):
    values = np.asarray(value)
    require(values.shape == shape and values.dtype.kind in 'fiu' and np.isfinite(values).all(),
            'Finite numeric diagnostic inputs with registered dimensions')
    return values.astype(float, copy=False)


def _close(a, b, shape, message):
    left, right = _finite(a, shape), _finite(b, shape)
    require(np.max(abs(left - right)) <= STATE, message)


def _row(tangent, actual):
    target = _finite(tangent['request'], (2,))
    prior = _finite(tangent['unchanged'], (2,))
    jac = _finite(tangent['slope'], (2, 2))
    bounds = _finite(tangent['radii'], (2,))
    gap = _finite(tangent['gap'], (2,))
    require(np.array_equal(gap, target - prior), 'Registered tangent target minus baseline')
    response = support.box.inspect(jac, gap, bounds)
    require(response == tangent['response'], 'Same registered nearest projection and exact distance')
    nearest = response['nearest']
    control = _finite(nearest['control'], (2,))
    actual_control = _finite(actual['control'], (2,))
    _close(actual_control, control, (2,), 'Actual solve uses the single registered proposal')
    _close(actual['target'], target, (2,), 'Same dated conditioning targets')
    require(set(actual['models']) == {'544', '558'}, 'Original and re-solved private moment means')
    old, new = [_finite(actual['models'][key]['mean_moments'], (2,)) for key in ('544', '558')]
    _close(old, prior, (2,), 'Same original moments and branch weights')
    for key, mean in (('544', old), ('558', new)):
        _close(actual['models'][key]['error'], mean - target, (2,), 'Private fitting error identity')
    exact = float(nearest['distance'])
    predicted = jac @ control
    _close(predicted, nearest['achieved'], (2,), 'Independent tangent displacement')
    residual = gap - predicted
    _close(np.linalg.norm(residual), exact, (), 'Independent distance to the projected point')
    # The residual exposes a face of the tangent image at the nearest point.
    # Its support is the sum of the two box radii times the absolute loadings.
    _close(bounds @ abs(jac.T @ residual), residual @ predicted, (),
           'Independent support identity at the nearest point')
    linear_error = jac @ actual_control - gap
    actual_unit = actual_control / bounds
    require(np.all(abs(actual_unit) <= 1. + STATE), 'Re-solved control remains in the registered box')
    return (old - target, new - target, linear_error, exact, response['exact_box'],
            response['within_tolerance'], abs(actual_unit) >= 1. - STATE)


def _counts(tangents, fitted):
    before, after, linear, minimum, exact, local, face = map(np.asarray, zip(
        *(_row(tangents[d], fitted[d]) for d in DAYS), strict=True))
    joint_before, joint_after = (np.linalg.norm(z, axis=1) for z in (before, after))
    joint_change = joint_before - joint_after
    component_change = abs(before) - abs(after)
    plan, basis = component_change.T
    reached = joint_after <= TOL
    return dict(
        months=len(DAYS),
        joint=dict(improved=int((joint_change > TOL).sum()),
                   worsened=int((joint_change < -TOL).sum()),
                   within_change_tolerance=int((abs(joint_change) <= TOL).sum())),
        saturation=dict(any=int(face.any(axis=1).sum()), demand=int(face[:, 0].sum()),
                        materials=int(face[:, 1].sum())),
        reach=dict(linear_exact=int(exact.sum()), linear_within_tolerance=int(local.sum()),
                   actual_within_tolerance=int(reached.sum()),
                   linear_exact_and_actual=int((exact & reached).sum()),
                   linear_within_tolerance_and_actual=int((local & reached).sum()),
                   linear_outside_tolerance_and_actual=int((~local & reached).sum())),
        approximation=dict(actual_below_linear_minimum=int((joint_after < minimum - TOL).sum()),
                           actual_above_linear_minimum=int((joint_after > minimum + TOL).sum()),
                           actual_within_linear_minimum_tolerance=int((abs(joint_after - minimum) <= TOL).sum()),
                           actual_moments_within_linear_prediction_tolerance=int(
                               (np.linalg.norm(after - linear, axis=1) <= TOL).sum())),
        tradeoff=dict(plan_improved_basis_worsened=int(((plan > TOL) & (basis < -TOL)).sum()),
                      basis_improved_plan_worsened=int(((basis > TOL) & (plan < -TOL)).sum())),
    )


def compare(tangent, edition_a, edition_b, group, tangent_hash):
    """Return only whole-window counts from the exact dual-edition private receipts."""
    check_hashes(tangent, support.FILES)
    require(edition_a == edition_b, 'Identical independently issued #560 editions')
    check_hashes(edition_a, report.FILES)
    require(edition_a['local'] == tangent_hash, 'Both #560 editions bind the exact #557 receipt')
    scored = edition_a['scored']
    check_hashes(scored, report.score.FILES)
    require((scored['id'], scored['family'], scored['policy']) == (559, 558, group),
            'Registered design and scoring ledger')
    n = 22
    audit = edition_a['audit']
    proofs = 8 * n
    require(len(DAYS) == n and audit['attempts'] == audit['accepted'] == proofs
            and audit['branches'] == proofs * 18720 and 0 <= audit['retries'] <= proofs,
            'Every target requires eight accepted original pairs and both collateral signs')
    for key in ('initial', 'raw', 'scaled'):
        require(0. <= audit['max_' + key] <= report.src.verify.ck.threshold(key),
                'Original replay tolerances')
    require(scored['coverage'] == dict(targets=n, dates=list(DAYS), missing={}),
            'No missing dates or branches in the registered calendar')
    tangents = tangent['details']
    require(support.summary(tangents) == tangent['summary'], 'Complete signed tangent cohort')
    fit = scored['conditioning_fit']
    require(fit['n'] == n and set(fit['monthly']) == set(tangents) == set(DAYS),
            'Compare only all twenty-two registered target dates')
    return _counts(tangents, fit['monthly'])


def run(base):
    """Read signed private sources and return the four groups' full-window counts."""
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT) and read(REG)['id'] == 565,
            'Registered design and a private study outside the repository')
    proof = fingerprints(FILES)
    groups = {}
    for ix, mode in report.src.old.h.r.keys():
        group = f'i{ix}_{mode}'
        path = base / '历史支撑557' / group / 'audit.json'
        manifest = base / '开盘切线557' / group / 'index.json'
        a, b = (base / '历史核验560' / group / version / 'audit.json' for version in 'AB')
        require(all(p.resolve().is_relative_to(base) and p.is_file() for p in (path, manifest, a, b))
                and not a.samefile(b), 'Separate private receipts and the original tangent manifest')
        stamp = digest(path)
        tangent = read(path)
        require(tangent['manifest'] == digest(manifest), 'Original tangent manifest')
        groups[group] = compare(tangent, read(a), read(b), group, stamp)
        require(stamp == digest(path), 'Unchanged private tangent receipt')
    require(proof == fingerprints(FILES), 'Stable source fingerprints')
    return dict(id=565, groups=groups)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    print(json.dumps(run(cli.parse_args().base), indent=2, allow_nan=False))
