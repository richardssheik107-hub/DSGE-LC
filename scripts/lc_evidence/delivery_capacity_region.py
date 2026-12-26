"""#509: joint production and activation support against a closed survey box."""

from fractions import Fraction

import numpy as np

from .record import require


STATES = ('compatible', 'uncertain', 'separated')


def exact(point):
    return tuple(Fraction(float(value)) for value in point)


def number(value):
    """Keep JSON numeric fields finite even when a derived difference overflows."""
    try:
        return float(value)
    except OverflowError:
        return None


def numbers(values):
    return [number(value) for value in values]


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def convex_hull(points):
    """Counterclockwise extreme vertices and their original row indices."""
    indices = {}
    for index, point in enumerate(points):
        indices.setdefault(point, index)
    unique = sorted(indices)
    if len(unique) <= 1:
        return [(indices[point], point) for point in unique]

    def chain(ordered):
        edge = []
        for point in ordered:
            while len(edge) >= 2 and cross(*edge[-2:], point) <= 0:
                edge.pop()
            edge.append(point)
        return edge

    boundary = chain(unique)[:-1] + chain(reversed(unique))[:-1]
    return [(indices[point], point) for point in boundary]


def edges(hull):
    if len(hull) >= 2:
        yield from zip(hull, hull[1:] + hull[:1], strict=True)


def status(gap, tolerance):
    if gap == 0:
        return 'compatible'
    return 'uncertain' if gap <= tolerance else 'separated'


def point_gap(point, box):
    return max(0, *(max(lo - x, x - hi) for x, (lo, hi) in zip(point, box, strict=True)))


def edge_hit(a, b, box):
    """Clip the edge's unit parameter interval against both observed bounds."""
    lower, upper = Fraction(0), Fraction(1)
    for start, end, (lo, hi) in zip(a, b, box, strict=True):
        delta = end - start
        if delta == 0:
            if not lo <= start <= hi:
                return None
            continue
        enter, leave = sorted(((lo - start) / delta, (hi - start) / delta))
        lower, upper = max(lower, enter), min(upper, leave)
        if lower > upper:
            return None
    return (lower + upper) / 2


def intersection(hull, box):
    """Return exact branch weights when the boundary hits or contains the box."""
    for (i, a), (j, b) in edges(hull):
        t = edge_hit(a, b, box)
        if t is not None:
            return [(i, 1 - t), (j, t)]
    if len(hull) < 3:
        return None
    # A convex box meeting the interior without crossing the polygon boundary
    # is contained in the polygon. A triangle fan locates its center.
    center = tuple((lo + hi) / 2 for lo, hi in box)
    i, a = hull[0]
    for (j, b), (k, c) in zip(hull[1:-1], hull[2:], strict=True):
        area = cross(a, b, c)
        weights = (cross(center, b, c), cross(a, center, c), cross(a, b, center))
        if min(weights) >= 0:
            return [(index, weight / area) for index, weight in zip((i, j, k), weights, strict=True)]
    return None


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def separating_axis(hull, box):
    """Maximize the support gap over normalized hull normals and box axes."""
    axes = []
    for normal in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        axes.append((normal, min(dot(normal, point) for _, point in hull)))
    for (_, a), (_, b) in edges(hull):
        inward = (a[1] - b[1], b[0] - a[0])
        room = abs(inward[0]) + abs(inward[1])
        normal = tuple(value / room for value in inward)
        axes.append((normal, dot(normal, a)))

    best = None
    for normal, model_min in axes:
        observed_max = sum(n * (hi if n >= 0 else lo)
                           for n, (lo, hi) in zip(normal, box, strict=True))
        gap = model_min - observed_max
        if best is None or gap > best[0]:
            best = (gap, normal, model_min, observed_max)
    return best


def weighted_point(points, weights):
    return tuple(sum(weight * points[index][j] for index, weight in weights) for j in range(2))


def region(points, hull, box, nearest, nearest_gap, tolerance):
    indices = [i for i, _ in hull]
    weights = [(nearest, Fraction(1))] if nearest_gap == 0 else intersection(hull, box)
    if weights is not None:
        weights = [(index, weight) for index, weight in weights if weight]
        point = weighted_point(points, weights)
        require(min(w for _, w in weights) > 0 and sum(w for _, w in weights) == 1
                and point_gap(point, box) == 0, 'Exact convex intersection witness')
        return dict(status='compatible', gap=0., gap_exact='0', vertices=indices,
                    witness=dict(indices=[index for index, _ in weights],
                                 weights=numbers(w for _, w in weights),
                                 weights_exact=[str(w) for _, w in weights],
                                 point=numbers(point), point_exact=[str(value) for value in point]),
                    separator=None)

    gap, normal, model_min, observed_max = separating_axis(hull, box)
    require(gap > 0 and abs(normal[0]) + abs(normal[1]) == 1, 'Exact strict separating axis')
    return dict(status=status(gap, tolerance), gap=number(gap), gap_exact=str(gap), vertices=indices,
                witness=None, separator=dict(normal=numbers(normal), normal_exact=[str(n) for n in normal],
                                             model_min=number(model_min), model_min_exact=str(model_min),
                                             observed_max=number(observed_max),
                                             observed_max_exact=str(observed_max)))


def projection(values, observed, tolerance):
    low, high = min(values), max(values)
    gap = max(0, observed[0] - high, low - observed[1])
    return dict(status=status(gap, tolerance), gap=number(gap), gap_exact=str(gap),
                model=numbers((low, high)), observed=numbers(observed),
                model_exact=[str(low), str(high)], observed_exact=[str(x) for x in observed])


def analyze(branches, q, c, *, tolerance=1.e-8):
    """Certify one date in the original branch coordinates.

    q and c are closed observed intervals; v=q-c is a derived projection.
    The tolerance preserves a band of small positive gaps without declaring an
    intersection. Touching sets have an exact nonnegative-weight witness.
    """
    data = np.asarray(branches, dtype=float)
    bounds = np.asarray([q, c], dtype=float)
    require(data.ndim == 2 and data.shape[1] == 2 and len(data) > 0 and np.isfinite(data).all(),
            'Nonempty finite N by 2 branch array')
    require(bounds.shape == (2, 2) and np.isfinite(bounds).all() and
            np.all(bounds[:, 0] <= bounds[:, 1]), 'Finite ordered closed observation intervals')
    require(np.isfinite(tolerance) and tolerance >= 0., 'Finite nonnegative ambiguity tolerance')
    points = [exact(row) for row in data]
    box = tuple(exact(row) for row in bounds)
    tol = Fraction(float(tolerance))
    gaps = [point_gap(point, box) for point in points]
    nearest = min(range(len(points)), key=gaps.__getitem__)
    labels = [status(gap, tol) for gap in gaps]
    hull = convex_hull(points)
    mean = tuple(sum(row[j] for row in points) / len(points) for j in range(2))
    mean_gap = point_gap(mean, box)
    qbounds, cbounds = box
    vbox = (qbounds[0] - cbounds[1], qbounds[1] - cbounds[0])
    return dict(
        branches=dict(status=labels[nearest], statuses=labels,
                      counts={name: labels.count(name) for name in STATES},
                      nearest_index=nearest, gap=number(gaps[nearest]), gap_exact=str(gaps[nearest])),
        hull=region(points, hull, box, nearest, gaps[nearest], tol),
        projections=dict(q=projection([row[0] for row in points], qbounds, tol),
                         c=projection([row[1] for row in points], cbounds, tol),
                         v=projection([row[0] - row[1] for row in points], vbox, tol)),
        uniform=dict(status=status(mean_gap, tol), gap=number(mean_gap), gap_exact=str(mean_gap),
                     point=numbers(mean), point_exact=[str(value) for value in mean]),
    )
