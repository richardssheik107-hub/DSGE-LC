"""Aggregate rank diagnostics for the registered #735 monthly screen."""

import json
from pathlib import Path

import numpy as np

from .record import ROOT, months, read, require


REG = ROOT / 'references/lc_evidence_dispatch_local_screen_20261229.json'
BOOK = ROOT / 'references/lc_evidence_delivery_book_20261226.json'
FILES = [REG, BOOK, Path(__file__).resolve()]
DESIGN = read(REG)
NAMES = tuple(DESIGN['names'])
OBSERVABLES = tuple(DESIGN['observables'])
CALENDAR = read(BOOK)
DATES = tuple(d for d in months(*CALENDAR['months']) if d != CALENDAR['exclude'])
SHARED = ('2026-02', '2026-03')
GROUPS = {'production': (0, 1, 2), 'inventory': (3, 4), 'demand_ore_finance': (5, 6, 7)}
COLUMNS = {
    'primary': (0, 1, 2, 3),
    'with_plan': (0, 1, 2, 3, 4),
    'without_q1': (0, 1, 2, 3),
    'without_basis': (0, 1, 2),
    'without_feb_mar': (0, 1, 2, 3),
}
ROWS = {
    name: tuple(i for i, day in enumerate(DATES)
                if not (name == 'without_q1' and int(day[5:]) <= 3)
                and not (name == 'without_feb_mar' and day in SHARED))
    for name in COLUMNS
}
COSINE_CUTOFF = .98
RATIO_CUTOFF = .001


def _rank(singular, shape):
    return int(np.count_nonzero(singular > max(shape) * np.finfo(float).eps * singular[0]))


def _spectrum(matrix):
    _, singular, vectors = np.linalg.svd(matrix, full_matrices=False)
    rank = _rank(singular, matrix.shape)
    maximum, minimum = float(singular[0]), float(singular[-1])
    if maximum:
        ratios = singular / maximum
        weak_count = int(np.count_nonzero(ratios < RATIO_CUTOFF))
        direction = vectors[-1].copy()
        if direction[np.argmax(abs(direction))] < 0.:
            direction *= -1.
        multiplicity = int(np.count_nonzero(abs(singular - minimum) <=
                                           max(matrix.shape) * np.finfo(float).eps * maximum))
        weakest = direction.tolist()
    else:
        ratios = weakest = None
        weak_count = multiplicity = matrix.shape[1]
    return dict(
        singular_values=singular.tolist(), singular_ratios=None if ratios is None else ratios.tolist(),
        s_min=minimum, numerical_rank=rank, kappa=maximum/minimum if rank == matrix.shape[1] else None,
        weak_count=weak_count, weakest_direction=weakest, weakest_multiplicity=multiplicity,
    )


def _diagnostics(matrix):
    strength = np.linalg.norm(matrix, axis=0)
    available = strength > 0.
    normal = np.divide(matrix, strength, out=np.zeros_like(matrix), where=available)
    cosine = np.clip(normal.T @ normal, -1., 1.)
    pairs = [[NAMES[i], NAMES[j]] for i in range(len(NAMES)) for j in range(i+1, len(NAMES))
             if abs(cosine[i, j]) > COSINE_CUTOFF]
    entries = [[float(cosine[i, j]) if available[i] and available[j] else None
                for j in range(len(NAMES))] for i in range(len(NAMES))]
    return dict(_spectrum(matrix), column_norms=strength.tolist(), cosine=entries,
                high_cosine_pairs=pairs)


def _scaled(jacobian, observed, rows, columns):
    n = len(rows)
    take = np.ix_(rows, columns)
    raw = jacobian[take] / np.sqrt(n)
    sample = observed[take]
    sd = (sample - sample[:1]).std(axis=0, ddof=1)
    missing = [OBSERVABLES[i] for i, s in zip(columns, sd, strict=True) if s == 0.]
    return raw, None if missing else raw / sd[None, :, None], missing


def _orthogonal_residual(matrix, nuisance):
    basis, singular, _ = np.linalg.svd(nuisance, full_matrices=False)
    rank = _rank(singular, nuisance.shape)
    if not rank:
        return matrix.copy(), rank
    basis = basis[:, :rank]
    residual = matrix - basis @ (basis.T @ matrix)
    # Set only floating-point residuals of exactly spanned columns to zero.
    tolerance = max(nuisance.shape) * np.finfo(float).eps
    residual[:, np.linalg.norm(residual, axis=0) <= tolerance*np.linalg.norm(matrix, axis=0)] = 0.
    return residual, rank


def _groups(matrix):
    result = {}
    for label, keep in GROUPS.items():
        other = tuple(i for i in range(len(NAMES)) if i not in keep)
        within = matrix[:, keep]
        conditional, removed = _orthogonal_residual(within, matrix[:, other])
        result[label] = dict(
            parameters=[NAMES[i] for i in keep],
            other_directions_rank=removed,
            others_fixed=_spectrum(within),
            conditional_on_others=_spectrum(conditional),
        )
    return result


def _extremes(values):
    finite = [(i, x) for i, x in enumerate(values) if x is not None]
    lo = min(finite, key=lambda item: item[1]) if finite else None
    hi = max(finite, key=lambda item: item[1]) if finite else None

    def row(entry):
        return None if entry is None else dict(omitted=DATES[entry[0]], value=entry[1])

    return dict(minimum=row(lo), maximum=row(hi), defined=len(finite))


def _leave_one(jacobian, observed, primary):
    singular, kappa, rank, weak, alignment = [], [], [], [], []
    direction = primary['weakest_direction'] if primary and primary['weakest_multiplicity'] == 1 else None
    for omit in range(len(DATES)):
        rows = tuple(i for i in ROWS['primary'] if i != omit)
        _, scaled, _ = _scaled(jacobian, observed, rows, COLUMNS['primary'])
        if scaled is None:
            for series in (singular, kappa, rank, weak, alignment):
                series.append(None)
            continue
        info = _spectrum(scaled.reshape(-1, len(NAMES)))
        singular.append(info['s_min'])
        kappa.append(info['kappa'])
        rank.append(info['numerical_rank'])
        weak.append(info['weak_count'])
        stable = direction is not None and info['weakest_multiplicity'] == 1
        alignment.append(float(min(1., abs(np.dot(info['weakest_direction'], direction)))) if stable else None)
    return dict(
        months_per_run=len(DATES)-1, s_min=_extremes(singular), kappa=_extremes(kappa),
        numerical_rank=_extremes(rank), weak_count=_extremes(weak),
        absolute_weakest_alignment=_extremes(alignment),
    )


def _opening(primary, nuisance):
    if primary is None:
        return dict(free_monthly=None, shared_feb_mar=None)
    shared = tuple(DATES.index(d) for d in SHARED)
    free = np.empty_like(primary)
    ranks = np.zeros(len(DATES), dtype=int)
    for i in range(len(DATES)):
        free[i], ranks[i] = _orthogonal_residual(primary[i], nuisance[i])
    common, rank = _orthogonal_residual(primary[list(shared)].reshape(-1, len(NAMES)),
                                        nuisance[list(shared)].reshape(-1, 2))
    joint = free.copy()
    joint[list(shared)] = common.reshape(len(shared), len(COLUMNS['primary']), len(NAMES))
    return dict(
        free_monthly=dict(nuisance_rank=int(ranks.sum()), **_diagnostics(free.reshape(-1, len(NAMES)))),
        shared_feb_mar=dict(nuisance_rank=int(ranks.sum()-ranks[list(shared)].sum()+rank),
                            **_diagnostics(joint.reshape(-1, len(NAMES)))),
    )


def summary(J, observed, dates, Z=None):
    """Summarize log-parameter sensitivities using the sealed 22-month calendar.

    Each block uses its own observed sample SDs and square-root month count.
    Observation levels, individual derivatives and the scaling SDs stay local.
    Zero observation variance leaves that standardized comparison undefined.
    """
    require(tuple(dates) == DATES, 'Registered #607 target dates in order')
    J, observed = map(np.asarray, (J, observed))
    for array, shape in ((J, (len(DATES), len(OBSERVABLES), len(NAMES))),
                         (observed, (len(DATES), len(OBSERVABLES)))):
        require(array.shape == shape and array.dtype.kind in 'fiu' and np.isfinite(array).all(),
                'Finite real monthly arrays in registered shape')
    J, observed = J.astype(float, copy=False), observed.astype(float, copy=False)
    if Z is not None:
        Z = np.asarray(Z)
        require(Z.shape == (*observed.shape, 2) and Z.dtype.kind in 'fiu' and np.isfinite(Z).all(),
                'Finite real monthly opening directions')
        Z = Z.astype(float, copy=False)

    blocks = {}
    primary = None
    for name, columns in COLUMNS.items():
        rows = ROWS[name]
        raw, scaled, missing = _scaled(J, observed, rows, columns)
        if name == 'primary':
            primary = scaled
        blocks[name] = dict(
            months=len(rows), observables=[OBSERVABLES[i] for i in columns],
            zero_sd_columns=missing, raw=_diagnostics(raw.reshape(-1, len(NAMES))),
            standardized=None if scaled is None else _diagnostics(scaled.reshape(-1, len(NAMES))),
        )
    stress = None
    if Z is not None:
        _, nuisance, _ = _scaled(Z, observed, ROWS['primary'], COLUMNS['primary'])
        stress = _opening(primary, nuisance)
    record = dict(
        id=DESIGN['id'], names=list(NAMES), observables=list(OBSERVABLES),
        blocks=blocks, groups=None if primary is None else _groups(primary.reshape(-1, len(NAMES))),
        leave_one=_leave_one(J, observed, blocks['primary']['standardized']), opening_stress=stress,
    )
    check(record)
    return record

_SPECTRUM_KEYS = (
    'singular_values', 'singular_ratios', 's_min', 'numerical_rank', 'kappa',
    'weak_count', 'weakest_direction', 'weakest_multiplicity',
)
_DIAGNOSTIC_KEYS = ('column_norms', 'cosine', 'high_cosine_pairs')
_LEAVE_KEYS = ('s_min', 'kappa', 'numerical_rank', 'weak_count', 'absolute_weakest_alignment')


def _fields(value, keys):
    require(type(value) is dict and value.keys() == set(keys), 'Expected only registered aggregate fields')


def _number(value):
    return type(value) in (int, float) and np.isfinite(value)


def _vector(value, length):
    require(type(value) is list and len(value) == length and all(_number(x) for x in value),
            'Expected numeric aggregate vector')
    return np.asarray(value)


def _check_spectrum(info, rows, columns, diagnostics=False, extra=()):
    keys = _SPECTRUM_KEYS + (_DIAGNOSTIC_KEYS if diagnostics else ()) + extra
    _fields(info, keys)
    s = _vector(info['singular_values'], columns)
    require(np.all(s[:-1] >= s[1:]) and s[-1] >= 0. and info['s_min'] == s[-1],
            'Ordered nonnegative singular values')
    expected_rank = _rank(s, (rows, columns))
    require(type(info['numerical_rank']) is int and info['numerical_rank'] == expected_rank,
            'Numerical rank matches signed cutoff')
    kappa = info['kappa']
    if expected_rank == columns:
        require(_number(kappa) and np.isclose(kappa, s[0]/s[-1], rtol=1e-12, atol=0.),
                'Finite condition number')
    else:
        require(kappa is None, 'Rank-deficient condition number is null')
    direction, ratios = info['weakest_direction'], info['singular_ratios']
    if s[0] == 0.:
        require(ratios is None and direction is None and
                info['weakest_multiplicity'] == info['weak_count'] == columns, 'Zero matrix spectrum')
    else:
        ratios = _vector(ratios, columns)
        direction = _vector(direction, columns)
        near = abs(s-s[-1]) <= max(rows, columns)*np.finfo(float).eps*s[0]
        require(np.allclose(ratios, s/s[0], rtol=1e-12, atol=0.) and
                info['weak_count'] == np.count_nonzero(ratios < RATIO_CUTOFF) and
                info['weakest_multiplicity'] == np.count_nonzero(near) and
                np.isclose(np.linalg.norm(direction), 1., rtol=1e-12, atol=0.) and
                direction[np.argmax(abs(direction))] > 0., 'Consistent signed weakest direction')
    if diagnostics:
        norms = _vector(info['column_norms'], columns)
        require((norms >= 0.).all() and np.isclose(np.linalg.norm(norms), np.linalg.norm(s),
                                                  rtol=1e-12, atol=0.), 'Consistent column strengths')
        cosine = info['cosine']
        require(type(cosine) is list and len(cosine) == columns and
                all(type(row) is list and len(row) == columns for row in cosine), 'Square cosine matrix')
        pairs = []
        for i in range(columns):
            for j in range(columns):
                x = cosine[i][j]
                if not norms[i] or not norms[j]:
                    require(x is None, 'Zero-norm cosine is null')
                    continue
                require(_number(x) and -1. <= x <= 1. and _number(cosine[j][i])
                        and np.isclose(x, cosine[j][i], rtol=0., atol=1e-12), 'Finite symmetric cosine')
                if i == j:
                    require(np.isclose(x, 1., rtol=0., atol=1e-12), 'Nonzero cosine diagonal')
                elif j > i and abs(x) > COSINE_CUTOFF:
                    pairs.append([NAMES[i], NAMES[j]])
        require(info['high_cosine_pairs'] == pairs, 'Registered absolute cosine flags')


def _check_leave(info):
    _fields(info, ('months_per_run', *_LEAVE_KEYS))
    require(info['months_per_run'] == len(DATES)-1, 'One original month omitted per run')
    for name in _LEAVE_KEYS:
        item = info[name]
        _fields(item, ('minimum', 'maximum', 'defined'))
        count = item['defined']
        require(type(count) is int and 0 <= count <= len(DATES), 'Defined leave-one count')
        if not count:
            require(item['minimum'] is None and item['maximum'] is None, 'Undefined extrema are null')
            continue
        for key in ('minimum', 'maximum'):
            row = item[key]
            _fields(row, ('omitted', 'value'))
            value = row['value']
            require(row['omitted'] in DATES and _number(value) and value >= 0., 'Valid leave-one extreme')
            if name == 'kappa':
                require(value >= 1., 'Condition number at least one')
            elif name == 'absolute_weakest_alignment':
                require(value <= 1., 'Alignment in [0, 1]')
            elif name in ('numerical_rank', 'weak_count'):
                require(type(value) is int and value <= len(NAMES), 'Leave-one dimension')
        require(item['minimum']['value'] <= item['maximum']['value'], 'Ordered leave-one extrema')


def check(record):
    """Verify a portable aggregate and reject fields outside its public schema."""
    json.dumps(record, allow_nan=False)
    _fields(record, ('id', 'names', 'observables', 'blocks', 'groups', 'leave_one', 'opening_stress'))
    require(record['id'] == 735 and tuple(record['names']) == NAMES and
            tuple(record['observables']) == OBSERVABLES and len(DATES) == 22, 'Registered screen identity')
    _fields(record['blocks'], COLUMNS)
    for name, columns in COLUMNS.items():
        block = record['blocks'][name]
        _fields(block, ('months', 'observables', 'zero_sd_columns', 'raw', 'standardized'))
        labels = [OBSERVABLES[i] for i in columns]
        require(block['months'] == len(ROWS[name]) and block['observables'] == labels,
                'Registered monthly and observable dimensions')
        missing = block['zero_sd_columns']
        require(type(missing) is list and missing == [label for label in labels if label in missing],
                'Registered zero-variance columns')
        shape = (block['months']*len(columns), len(NAMES))
        _check_spectrum(block['raw'], *shape, diagnostics=True)
        if missing:
            require(block['standardized'] is None, 'No standardized zero-variance block')
        else:
            _check_spectrum(block['standardized'], *shape, diagnostics=True)

    primary = record['blocks']['primary']['standardized']
    group = record['groups']
    if primary is None:
        require(group is None, 'No group diagnostics without primary scaling')
    else:
        _fields(group, GROUPS)
        for name, take in GROUPS.items():
            item = group[name]
            _fields(item, ('parameters', 'other_directions_rank', 'others_fixed', 'conditional_on_others'))
            removed = item['other_directions_rank']
            require(item['parameters'] == [NAMES[i] for i in take] and
                    type(removed) is int and 0 <= removed <= len(NAMES)-len(take), 'Registered group')
            for mode in ('others_fixed', 'conditional_on_others'):
                _check_spectrum(item[mode], len(DATES)*len(COLUMNS['primary']), len(take))

    _check_leave(record['leave_one'])
    stress = record['opening_stress']
    if stress is not None:
        _fields(stress, ('free_monthly', 'shared_feb_mar'))
        if primary is None:
            require(stress['free_monthly'] is None and stress['shared_feb_mar'] is None,
                    'No opening stress without primary scaling')
        else:
            for name, max_rank in (('free_monthly', 2*len(DATES)), ('shared_feb_mar', 2*(len(DATES)-1))):
                item = stress[name]
                _check_spectrum(item, len(DATES)*len(COLUMNS['primary']), len(NAMES),
                                diagnostics=True, extra=('nuisance_rank',))
                removed = item['nuisance_rank']
                require(type(removed) is int and 0 <= removed <= max_rank, 'Opening nuisance rank')
            require(stress['shared_feb_mar']['nuisance_rank'] <= stress['free_monthly']['nuisance_rank'],
                    'Shared opening restricts monthly nuisance spans')
    return True
