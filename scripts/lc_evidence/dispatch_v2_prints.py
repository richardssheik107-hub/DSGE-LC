"""#817. Signed printed production levels and their shared denominator."""

from math import isclose, log
from pathlib import Path

import numpy as np

from . import (dispatch_execution_clock as execution, dispatch_forecast_inputs as forecast,
               dispatch_plan_tilt as tilt)
from .record import ROOT, read, require

FILES = list(dict.fromkeys([
    *execution.FILES, execution.PUBLIC, *tilt.FILES, tilt.PUBLIC, tilt.forecast.PUBLIC,
    Path(__file__).resolve(), ROOT / 'tests/test_lc_dispatch_v2_prints.py',
]))
DAYS = forecast.DAYS
LEVELS = ('q0', 'h', 'q1', 'q0_half', 'h_half', 'q1_half')
TOL = 1.e-12


def _box(values, announced, realized):
    row = np.asarray(values, dtype=float)
    require(row.shape == (6,) and np.isfinite(row).all(), 'Six finite printed production entries')
    b, h, y, db, dh, dy = row.tolist()
    require(b > db >= 0. and h > dh >= 0. and y > dy >= 0.,
            'Positive printed levels and nonnegative half-steps')
    require(isclose(log(h/b), announced, rel_tol=0., abs_tol=TOL) and
            isclose(log(y/b), realized, rel_tol=0., abs_tol=TOL),
            'Both #733 ratios must use the same printed prior output')
    hlo, hhi, ylo, yhi, blo, bhi = h-dh, h+dh, y-dy, y+dy, b-db, b+db
    np.testing.assert_allclose((log(hlo/bhi), log(hhi/blo)), tilt.announcement(row),
                               rtol=0., atol=TOL)
    return hlo, hhi, ylo, yhi, blo, bhi


def _assemble(panel, clock, components):
    require(tuple(panel['dates']) == tuple(components) == DAYS, 'Frozen #733 and #810 date order')
    rows = np.column_stack([panel['production'][key] for key in LEVELS])
    planned, realized = panel['plan'], panel['actual'][:, 1]
    np.testing.assert_allclose(planned, clock['plan'], rtol=0., atol=TOL)
    np.testing.assert_allclose(realized, clock['steel'], rtol=0., atol=TOL)
    early, joint, expanded = (clock[key] for key in ('early', 'joint', 'expanded'))
    require(all(flag.shape == (len(DAYS),) and flag.dtype == np.dtype(bool)
                for flag in (early, joint, expanded)) and not np.any(joint & ~early),
            'Nested and complete #751 disclosure masks')
    boxes, masks = {}, {}
    for i, day in enumerate(DAYS):
        require(np.array_equal(rows[i], components[day]['observed']),
                'Printed levels and half-steps disagree between #733 and signed #810 for ' + day)
        boxes[day] = _box(rows[i], planned[i], realized[i])
        masks[day] = bool(early[i]), bool(joint[i])
    targets = [day for day, changed in zip(DAYS, expanded, strict=True) if changed]
    previous = [day for day in DAYS if forecast.rounds._previous(day) in targets]
    return boxes, masks, dict(expanded_target=targets, expanded_previous=previous)


def load(study, lab, edition):
    """Return private tonne boxes and #751 clock masks, plus public-safe provenance.

    Each box is (Hlo, Hhi, Ylo, Yhi, Blo, Bhi). H is the announced plan, Y
    the original printed realization, and B the common prior realization.
    Each mask is (early, joint). Survey expansion is flagged without replacing
    the original realization or treating it as a same-population comparison.
    """
    study, lab = Path(study).resolve(), Path(lab).resolve()
    require(edition in ('A', 'B') and lab.is_dir() and not lab.is_relative_to(ROOT),
            'Signed local #810 archive and edition')
    report = read(tilt.PUBLIC)
    tilt_signature = tilt.verify(report)
    archive = read(lab / 'plan810' / f'details{edition}.json')
    require(tilt.CANONICAL(archive) == report['private_sha'], 'Sealed #810 detail archive')
    panel = forecast.load(study, edition)
    require(archive['archives']['forecast'] == panel['sha256'], 'Same signed #733 inputs in #810')
    clock = execution.timing.observed(study / '交付与存量_20261226')
    timing = read(execution.PUBLIC)
    timing_signature = execution.verify(timing)
    boxes, masks, scope = _assemble(panel, clock, archive['components'])
    groups = timing['groups']
    require((len(boxes), sum(pair[0] for pair in masks.values()), sum(pair[1] for pair in masks.values()),
             len(scope['expanded_target'])) ==
            (groups['all']['n'], groups['early']['n'], groups['joint']['n'], groups['all']['bridges']),
            'Original #751 22/8/6 roster and survey expansion census')
    for i, group in enumerate(('early', 'joint')):
        require(sum(masks[d][i] for d in scope['expanded_target']) == groups[group]['bridges'],
                'Original #751 expansion flags within each visibility window')
    proof = dict(signatures=dict(forecast733=panel['sha256'], execution751=timing_signature,
                                 plan810=tilt_signature, plan810_archive=report['private_sha']),
                 scope=scope)
    return boxes, masks, proof
