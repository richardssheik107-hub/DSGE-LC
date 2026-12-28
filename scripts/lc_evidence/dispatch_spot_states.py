"""#672. Two dated spot accounts and their original information sets."""
from pathlib import Path

import numpy as np

from . import dispatch_defer_problem as surprise, dispatch_titles_rows as titles
from .record import require


FILES = list(dict.fromkeys([*surprise.FILES, *titles.FILES, Path(__file__).resolve()]))
FIELDS = ('spot', 'q', 'gate', 'picked', 'ds', 'plant_stock', 'inv', 'held', 'client',
          'earmarked', 'planned', 'c', 'previous_q', 'previous_stock', 'batch_new',
          'unassigned', 'due', 'due_next', 'held_old', 'defer', 'backlog')


def _path(m, x, states, controls, j, start, allocate, option, previous=None):
    """Rebuild links and full ledgers through the first month after the target."""
    checked = {}
    for i in range(start, j+2):
        s, u = states[i-start], controls[i-start]
        shock = [0, 1, 2, 3, 23, 24]
        titles._same(s[:, shock]-x[i][:, shock])
        if previous is not None:
            ps, pz = previous
            full = titles._real(m.successors(ps, pz), (len(ps), 16, 27))
            titles._same(full[:, 1::2].reshape(-1, 27)-s[:, :27])
        z = allocate(s, u)
        move = carried = np.zeros(len(s))
        if option and i == j:
            move = u[:, 32]*m.qref
            # S stores normalized tons; A stores an unconstrained coordinate.
            if option == 'A':
                move = np.clip(move, 0., (1.-m.e)*(1.-m.late)*s[:, 5])
        if option and i == j+1:
            carried = np.repeat(previous[1]['defer'], 8)
            titles._same(s[:, 27]-carried)
        for name, expected in (('defer', move), ('backlog', carried)):
            require(name in z or not (option and i >= j), 'Complete deferral and repayment fields')
            if name in z:
                titles._same(titles._real(z[name], (len(s),))-expected)
        titles._ledger(m, s, z, move, carried, previous[1] if previous is not None else None)
        previous = checked[i] = (s, z)
    return checked


def _snapshot(m, here, future, term):
    s, z = here
    n = len(s)
    require(s.shape == (n, 27) and len(future[0]) == 8*n, 'Eight flat children per spot account')
    older = (s[:, 19]-(1.-m.late)*s[:, 5])/m.late
    opening = s[:, 18]+m.e*s[:, 19]/m.loss+m.pickup_r*older
    columns = dict(z, gate=z['gate_out'], previous_q=s[:, 4], previous_stock=opening)
    for k in ('defer', 'backlog'):
        columns.setdefault(k, np.zeros(n))
    row = {k: titles._real(columns[k], (n,)).copy() for k in FIELDS}
    require(min(row[k].min() for k in ('spot', 'previous_q', 'previous_stock')) > 0.,
            'Positive spot and inherited production and plant stock')
    row['terms'] = {}
    if term is not None:
        parts = term(m, s, z, future[1])
        require(isinstance(parts, dict) and parts and all(isinstance(k, str) for k in parts),
                'Named additive spot components')
        row['terms'] = {k: titles._real(a, (n,)).copy() for k, a in parts.items()}
        require(np.max(np.abs(sum(row['terms'].values())-row['spot'])) <= 1.e-8,
                'Sum of components must reproduce spot at every address')
    return row


def _expand(row):
    """Repeat the parent account, including its own ex ante spot components."""
    return dict({k: np.repeat(row[k], 8) for k in FIELDS},
                terms={k: np.repeat(a, 8) for k, a in row['terms'].items()})


def levels(t, x, v, j, prob, X, V, U, W, Z, Y, term=None):
    """Return {arm: (prior, target)} with 8**j unnormalized rows per date.

    Inputs follow #668. S inherits D's earlier expectations and A0 inherits
    A's. Only the target's own expectation uses the surprise or revoked suffix.
    term(m, state, allocation, flat_children) is evaluated before expansion.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and prob.j == j and prob.inner is t and prob.m is m
            and m.e == m.late == .25 and m.pickup_r == .09375 and m.tau == .5
            and m.title_excluded == 0. and 0. < m.loss <= 1. and m.qref > 0.
            and np.array_equal(t.prob, np.full(8, .125)) and (term is None or callable(term)),
            'Dated BOTH accounting and callable spot decomposition')
    titles._layout(x, v, 0)
    titles._layout(X, V, 0, j)
    titles._layout(U, W, j, j)
    titles._layout(Z, Y, j)
    require(np.array_equal(prob.start, x[0]) and np.array_equal(X[0], x[0])
            and np.array_equal(U[0], x[j]) and np.array_equal(Z[0], X[j]),
            'Common initial states and complete inherited target states')
    forest = surprise.Forest(t, x, v, j)
    d = _path(m, x, x, v, j, 0, t.allocation, None)
    a = _path(m, x, X, V, j, 0, prob.allocation, 'A')
    s = _path(m, x, U, W, j, j, forest.allocation, 'S', d[j-1])
    revoked = _path(m, x, Z, Y, j, j, t.allocation, None, a[j-1])
    prior_d = _snapshot(m, d[j-1], d[j], term)
    prior_a = _snapshot(m, a[j-1], a[j], term)
    result = {}
    for name, prior, branch in (('D', prior_d, d), ('S', prior_d, s),
                                ('A', prior_a, a), ('A0', prior_a, revoked)):
        parent = _expand(prior)
        target = _snapshot(m, branch[j], branch[j+1], term)
        titles._same(parent['q']-target['previous_q'], parent['plant_stock']-target['previous_stock'])
        result[name] = parent, target
    return result
