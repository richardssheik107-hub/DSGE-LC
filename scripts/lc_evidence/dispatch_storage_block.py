"""#682. Re-solve future free inventory with the rest of the signed path frozen."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .record import require


HERE = Path(__file__).resolve().parent
FILES = [HERE / 'dispatch_carry_terms.py', HERE / 'live_floor_verify.py', Path(__file__).resolve()]
FIELDS = ('spot', 'q', 'inv', 'U', 'batch_new', 'client', 'earmarked', 'ds', 'producer', 'prior')
RAW, INTERNAL = 1.e-8, 1.e-11
CHILDREN, MAX_STEPS, BACKTRACK = 8, 32, 20


def _levels(levels):
    require(len(levels) in (3, 4), 'Target, all original dynamic successors and the terminal layer')
    rows = []
    for source in levels:
        require(isinstance(source, Mapping) and set(FIELDS) <= source.keys(), 'Complete frozen storage fields')
        row = {name: np.asarray(source[name]) for name in FIELDS}
        shape = row['inv'].shape
        require(len(shape) == 1 and shape[0] > 0 and
                all(x.shape == shape and x.dtype.kind in 'fiu' and np.isfinite(x).all() for x in row.values()),
                'Finite real storage quantities at every address')
        row = {name: x.astype(float, copy=False) for name, x in row.items()}
        require(all((row[k] > 0.).all() for k in ('spot', 'q', 'producer', 'ds')) and
                all((row[k] >= 0.).all() for k in ('batch_new', 'client', 'earmarked', 'U')) and
                all((row[k] >= -RAW).all() for k in ('inv', 'prior')), 'Admissible signed input levels')
        if rows:
            previous = np.repeat(rows[-1]['inv'], CHILDREN)
            require(row['prior'].shape == previous.shape and np.max(abs(row['prior'] - previous)) <= RAW,
                    'Parent-major successors and the original inherited inventory')
        rows.append(row)
    return rows


class _Block:
    def __init__(self, m, rows):
        p = m.p
        self.a, self.d, self.u = p.inventory_survival, m.share, m.u
        self.linear, self.quadratic = p.storage_linear, p.storage_quadratic
        self.qref, self.pref = m.qref, m.pref
        source = [self.a, self.d, self.u, m.factor, m.c0.spot, m.c0.q, self.qref, self.pref,
                  self.linear, self.quadratic, p.beta, p.gamma[1]]
        require(np.isfinite(source).all() and 0. < self.a <= 1. and 0. < self.d <= 1. and
                min(self.u, self.quadratic) >= 0. and
                min(m.factor, m.c0.spot, m.c0.q, self.qref, self.pref, p.beta) > 0.,
                'Original finite stock adjustment and discount parameters')
        self.k = m.factor * m.c0.spot / m.c0.q
        self.c = (1 - self.d) * self.a
        self.rows = rows
        self.available = [r['q'] - r['client'] - r['earmarked'] for r in rows]
        self.weights = [p.beta / CHILDREN * (r['producer'][:, None] / f['producer'].reshape(-1, CHILDREN))**p.gamma[1]
                        for r, f in zip(rows[1:-1], rows[2:], strict=True)]
        require(all(np.isfinite(w).all() and (w > 0.).all() for w in self.weights), 'Finite positive frozen SDF')

    def inventory_inputs(self, stocks):
        prior = [self.rows[0]['prior'], *(np.repeat(s, CHILDREN) for s in stocks[:-1])]
        hurry = [self.d * (q - s) - self.c * j for q, s, j in zip(self.available, stocks, prior, strict=True)]
        urgency = [self.u * np.maximum(h, 0.) for h in hurry]
        return prior, hurry, urgency

    def evaluate(self, stocks):
        prior, hurry, urgency = self.inventory_inputs(stocks)
        gradients = []
        for j, w in enumerate(self.weights, 1):
            i, f = stocks[j], stocks[j + 1]
            local = (self.rows[j]['spot'] + self.linear + self.quadratic * i
                     + self.k * (i - prior[j]) - self.d * urgency[j])
            future = self.a * self.rows[j + 1]['spot'] + self.c * urgency[j + 1] + self.k * (f - np.repeat(i, CHILDREN))
            gradients.append(local - (w * future.reshape(-1, CHILDREN)).sum(axis=1))
        return gradients, hurry

    def score(self, stocks, gradients):
        error = 0.
        for i, g in zip(stocks[1:-1], gradients, strict=True):
            q, p = i / self.qref, g / self.pref
            residuals = (np.minimum(q, p), np.where(q < p, i, g), np.minimum(i, 0.),
                         np.minimum(g, 0.), np.minimum(i, g), i * g)
            error = max(error, *(float(np.max(abs(r))) for r in residuals))
        require(np.isfinite(error), 'Finite original inventory KKT residuals')
        return error

    def direction(self, stocks, gradients, hurry):
        diag, above, below, rhs = [], [], [], []
        cross = self.u * self.d * self.c
        for j, (g, w) in enumerate(zip(gradients, self.weights, strict=True), 1):
            i = stocks[j]
            free = i / self.qref >= g / self.pref
            active = hurry[j] > 0.
            child = (hurry[j + 1] > 0.).reshape(-1, CHILDREN)
            own = (self.quadratic + self.k * (1. + w.sum(1)) + self.u * self.d**2 * active
                   + self.u * self.c**2 * (w * child).sum(1))
            diag.append(np.where(free, own, 1.))
            above.append(np.where(free, -self.k + cross * active, 0.))
            below.append(np.where(free[:, None], w * (-self.k + cross * child), 0.))
            rhs.append(-np.where(free, g, i))

        # A bound row has only its diagonal. Free rows are the original
        # gradient Jacobian, equivalent by positive path weights to the
        # strictly convex storage Hessian with the boundary stocks fixed.
        for j in range(len(diag) - 1, 0, -1):
            require(np.isfinite(diag[j]).all() and (diag[j] > 0.).all(), 'Positive storage Schur pivot')
            child_multiplier = below[j - 1] / diag[j].reshape(-1, CHILDREN)
            diag[j - 1] -= (child_multiplier * above[j].reshape(-1, CHILDREN)).sum(1)
            rhs[j - 1] -= (child_multiplier * rhs[j].reshape(-1, CHILDREN)).sum(1)
        require(np.isfinite(diag[0]).all() and (diag[0] > 0.).all(), 'Positive storage Schur root pivot')
        steps = [rhs[0] / diag[0]]
        for j in range(1, len(diag)):
            steps.append((rhs[j] - above[j] * np.repeat(steps[-1], CHILDREN)) / diag[j])
        require(all(np.isfinite(step).all() for step in steps), 'Finite inventory update')
        return steps


def solve(m, levels, initial):
    """Return fixed target stock, solved dynamic stocks, fixed leaf stock and step count.

    Urgency is recomputed at every node, including the fixed terminal stock
    with its new inherited stock. The storage equations use frozen producer
    SDFs and the original eight equally weighted successors. Changes in
    flexible delivery and other economic constraints are outside this block.
    """
    rows = _levels(levels)
    root = np.asarray(initial)
    require(root.shape == rows[0]['inv'].shape and root.dtype.kind in 'fiu' and
            np.isfinite(root).all() and (root >= 0.).all(), 'One nonnegative stock per fixed target address')
    original = [row['inv'] for row in rows]
    stocks = [root.astype(float, copy=True), *(np.maximum(s, 0.) for s in original[1:-1]), original[-1].copy()]
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        block = _Block(m, rows)
        _, _, original_urgency = block.inventory_inputs(original)
        require(all(np.max(abs(u - row['U'])) <= RAW for u, row in zip(original_urgency, rows, strict=True)),
                'Frozen path must reproduce the original urgency charge')
        gradients, hurry = block.evaluate(stocks)
        error = block.score(stocks, gradients)
        steps = 0
        while error > INTERNAL and steps < MAX_STEPS:
            direction = block.direction(stocks, gradients, hurry)
            for back in range(BACKTRACK + 1):
                alpha = 2.**(-back)
                try:
                    dynamic = [np.maximum(s + alpha * z, 0.) for s, z in zip(stocks[1:-1], direction, strict=True)]
                    trial = [stocks[0], *dynamic, stocks[-1]]
                    g, h = block.evaluate(trial)
                    score = block.score(trial, g)
                except FloatingPointError:
                    continue
                if score < error:
                    stocks, gradients, hurry, error = trial, g, h, score
                    steps += 1
                    break
            else:
                break
        require(error <= RAW, f'Frozen-path inventory KKT failed at {error:.9g}')
    return stocks, steps
