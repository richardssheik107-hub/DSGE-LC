"""#661. Compare signed #608 histories and paired, one-time deferral histories."""

from itertools import combinations
from pathlib import Path

import numpy as np

from . import dispatch_joint_screen as screen, dispatch_release as released, dispatch_scores as scoring
from .record import read, require


DATES = screen.market.DATES
RULE = 'i1_near'
ARM = 'both'
BAND = screen.BAND
MODES = ('sign', 'close')
FIELDS = 'PQIB'
COORDS = [(j,) for j in range(4)] + list(combinations(range(4), 2)) + [(0, 1, 3), (0, 1, 2, 3)]
COLS = tuple(''.join(FIELDS[j] for j in axes) for axes in COORDS)
AXES = np.array([[j in axes for j in range(4)] for axes in COORDS])
FILES = list(dict.fromkeys([*screen.FILES, screen.PUBLIC, *released.FILES, released.PUBLIC,
                            *scoring.FILES, Path(__file__).resolve()]))


def _finite(values, shape):
    require(isinstance(values, np.ndarray) and values.shape == shape and values.dtype.kind in 'fiu',
            'Expected real arrays on the complete #608 calendar and original branch grid')
    with np.errstate(over='ignore'):
        values = values.astype(float, copy=False)
    require(np.isfinite(values).all(), 'Finite market inputs')
    return values


def _branch_matches(rows, actual):
    sign = screen.prior.directions(rows) == screen.prior.directions(actual)
    with np.errstate(over='ignore'):
        close = sign & (np.abs(rows - actual) <= BAND)
    return np.stack([(mask[:, None, :] | ~AXES).all(axis=2) for mask in (sign, close)])


def _opportunities(truth, reference, candidate):
    has_match, probabilities = [], []
    for arm in (reference, candidate):
        hits = [_branch_matches(rows, actual) for rows, actual in zip(arm, truth, strict=True)]
        has_match.append(np.stack([mask.any(axis=1) for mask in hits]))
        probabilities.append(np.stack([mask.mean(axis=1) for mask in hits]).mean(axis=0))
    before, after = has_match
    return {mode: dict(reference_dates=before[:, j].sum(axis=0).tolist(),
                       candidate_dates=after[:, j].sum(axis=0).tolist(),
                       gained_dates=(~before[:, j] & after[:, j]).sum(axis=0).tolist(),
                       lost_dates=(before[:, j] & ~after[:, j]).sum(axis=0).tolist(),
                       reference_mass=probabilities[0][j].tolist(),
                       candidate_mass=probabilities[1][j].tolist())
            for j, mode in enumerate(MODES)}


def _verify_baseline(conditional, branches):
    public = read(released.PUBLIC)
    released.verify(public)
    earlier = public['markets'][RULE][ARM]['markets']['steel']['hits']
    hits = conditional['full']['direction_hits']['reference']
    require([hits[field] for field in released.FIELDS] == earlier,
            'Reference conditional means must reproduce published #608 steel direction counts')

    public = read(screen.PUBLIC)
    screen.verify(public)
    earlier = public['series'][f'{ARM}_{RULE}']['all']
    shared = ('P', 'Q', 'B', 'PQ', 'PB', 'QB', 'PQB')
    old_columns = [screen.COLS.index(field) for field in shared]
    new_columns = [COLS.index(field) for field in shared]
    for old_mode, mode in zip((0, 2), MODES, strict=True):
        row = branches[mode]
        require(np.array_equal(np.asarray(row['reference_dates'])[new_columns],
                               np.asarray(earlier['support'][old_mode])[old_columns]),
                'Reference branches must reproduce published #653 support')
        np.testing.assert_allclose(np.asarray(row['reference_mass'])[new_columns],
                                   np.asarray(earlier['mass'][old_mode])[old_columns] / len(DATES),
                                   rtol=0., atol=1.e-12,
                                   err_msg='Reference branches must reproduce published #653 mass')


def evaluate(base, truth, reference, candidate):
    """Score the fixed 22 steel targets in P,Q,I,B order, with #608 branch weights.

    Base is the private delivery workspace. Each input arm must contain the
    caller-authenticated #608 branch grid in target order. Stock is the third
    log coordinate here, including in PQIB, with the same band as the others.
    No path selection, refitting, branch exports or per-target scores.
    """
    require(len(DATES) == len(reference) == len(candidate) == 22 and BAND == .01,
            'All 22 paired targets and the original log band')
    actual = _finite(truth, (22, 4))
    schedule = {date: screen.market.market.opening(date) for date in DATES}
    groups = {date: month for date, (month, _) in schedule.items()}
    shapes = [(8**layer, 4) for _, layer in schedule.values()]
    require(len(set(groups.values())) == 21 and sorted(shapes) == [(64, 4)] * 21 + [(512, 4)],
            'Original announcement groups and delayed observation')
    a, b = ([_finite(block, shape) for block, shape in zip(arm, shapes, strict=True)]
            for arm in (reference, candidate))
    early = screen.market.timing.private_flags(Path(base).parent)
    require(sum(early.values()) == 6, 'Original six conservative-clock dates')
    mean = lambda arm: {date: block.mean(axis=0) for date, block in zip(DATES, arm, strict=True)}
    conditional = scoring.score(DATES, dict(zip(DATES, actual, strict=True)),
                                mean(a), mean(b), early, groups)
    branches = _opportunities(actual, a, b)
    _verify_baseline(conditional, branches)
    return dict(n=len(DATES), band=BAND, columns=list(COLS), branches=branches,
                conditional_means=conditional)
